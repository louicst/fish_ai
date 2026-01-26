import os, re, time, math, pathlib, random, collections
from io import BytesIO
import requests
from PIL import Image, ImageOps
from tqdm import tqdm

# ⚙️ The Master Plan (Settings)
INAT_API = "https://api.inaturalist.org/v1"
FISH_TAXON_ID = 47178                 # Class: Actinopterygii (Ray-finned fishes)
COUNTRIES = ["France", "Italy"]       # Our geographic focus
TOP_SPECIES = 50                      # Let's focus on the 50 most common species across FR + IT
PER_SPECIES_LIMIT = 70               # Grab up to 70 photos for each fish
MAX_TOTAL = TOP_SPECIES * PER_SPECIES_LIMIT  # A hard cap so we don't accidentally fill the drive

# Dealing with existing data: do we pick up where we left off or skip ahead?
SPECIES_EXISTING_MODE = "resume"      # "resume" to fill gaps, "skip" to move past finished folders
MIN_EXISTING_TO_SKIP = 1              # If skip mode is on, how many images count as "done"?
EXTS = {".jpg", ".jpeg", ".png"}

# License Check: Switched OFF to maximize the dataset as requested
FILTER_OPEN_LICENSES = False
OPEN_PHOTO_LICENSES = {
    "CC0","CC-BY","CC-BY-NC","CC-BY-SA","CC-BY-NC-SA","CC-BY-ND","CC-BY-NC-ND"
}

# Quality Standards: Let's make sure the data is actually usable
PREFER_ORIGINAL = True                # Aim for the highest resolution first
MIN_SIDE = 320                        # Toss out anything smaller than 320px
JPEG_QUALITY = 95                     # High-quality saves for training
TIMEOUT = 60                          # Don't hang forever on a slow server

OUT_DIR = pathlib.Path("data/train")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------- The Toolbox ----------------

def sanitize(name: str) -> str:
    """Cleans up names to make them safe for file systems (no weird characters)."""
    return re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip()

def get_place_id(name: str) -> int:
    """Asks iNat for the numeric ID of a country name."""
    r = requests.get(f"{INAT_API}/places/autocomplete", params={"q": name}, timeout=TIMEOUT)
    r.raise_for_status()
    res = r.json().get("results", [])
    if not res:
        raise ValueError(f"iNaturalist doesn't recognize the place: {name}")
    return res[0]["id"]

def fetch_species_counts(place_id: int, taxon_id: int, per_page=200, max_pages=50):
    """Iterates through the list of species seen in a specific area."""
    for page in range(1, max_pages + 1):
        params = {
            "place_id": place_id, "taxon_id": taxon_id,
            "quality_grade": "research", "photos": "true",
            "per_page": per_page, "page": page,
            "verifiable": "true", "order_by": "count", "order": "desc",
        }
        r = requests.get(f"{INAT_API}/observations/species_counts", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        results = r.json().get("results", [])
        if not results:
            break
        for row in results:
            yield row

def fetch_observations(place_id: int, taxon_id: int, per_page=200, max_obs=20000):
    """Finds individual observations for a specific species so we can get their photos."""
    page, fetched = 1, 0
    while True:
        params = {
            "place_id": place_id, "taxon_id": taxon_id,
            "quality_grade": "research", "photos": "true",
            "per_page": per_page, "page": page,
            "order": "desc", "order_by": "created_at",
        }
        r = requests.get(f"{INAT_API}/observations", params=params, timeout=TIMEOUT)
        r.raise_for_status()
        results = r.json().get("results", [])
        if not results:
            break
        for obs in results:
            yield obs
            fetched += 1
            if fetched >= max_obs:
                return
        page += 1

def candidate_photo_urls(p: dict) -> list[str]:
    """
    iNat gives us square thumbnails by default. This helper hunts for 
    the original or 'large' versions of those same photos.
    """
    cand = []
    # Check if the API already gave us high-res links
    for k in ("original_url", "large_url", "medium_url", "url", "small_url", "square_url"):
        if p.get(k):
            cand.append(p[k])
    
    # If we only have a thumbnail URL, try to guess the URL for the bigger version
    base = p.get("url") or p.get("square_url") or ""
    if base and ("square" in base or "small" in base or "medium" in base):
        for size in ("original", "large", "medium", "small"):
            cand.append(base.replace("square", size).replace("small", size).replace("medium", size))
    
    # Clean up duplicates while keeping our preference order
    out, seen = [], set()
    for u in cand:
        if u and u not in seen:
            seen.add(u); out.append(u)
    return out

def download_any_size_photo(photo_dict: dict, out_path: pathlib.Path) -> bool:
    """Tries various sizes for a photo until one works and meets our size requirements."""
    headers = {"User-Agent": "fish-downloader/1.0"}
    for url in candidate_photo_urls(photo_dict):
        try:
            resp = requests.get(url, timeout=TIMEOUT, headers=headers)
            resp.raise_for_status()
            im = Image.open(BytesIO(resp.content))
            
            # Fix orientation based on EXIF and standardize to RGB
            im = ImageOps.exif_transpose(im).convert("RGB")
            
            if min(im.size) < MIN_SIDE:
                continue  # Skip if it's too tiny; maybe the next URL candidate is better
            
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
            return True
        except Exception:
            continue
    return False

def count_existing_images(dirpath: pathlib.Path) -> int:
    """Check how many valid images we already have in a folder."""
    if not dirpath.exists():
        return 0
    return sum(1 for p in dirpath.glob("*") if p.suffix.lower() in EXTS)

# --------------- The Mission ----------------

def main():
    # 1) Figure out the internal iNat IDs for our target countries
    print("Mapping country names to iNaturalist IDs…")
    place_ids = {}
    for c in COUNTRIES:
        try:
            place_ids[c] = get_place_id(c)
            print(f"  {c}: {place_ids[c]}")
        except Exception as e:
            print(f"  ⚠️ {c}: {e}")
    if not place_ids:
        raise SystemExit("Couldn't resolve any places. Check your internet or the country names.")

    # 2) Rank the most common fish across all target regions
    counts = collections.Counter()
    taxon_info = {}

    print("\nCounting fish species in France and Italy…")
    for country, pid in place_ids.items():
        print(f"  → Checking {country}")
        for row in tqdm(fetch_species_counts(pid, FISH_TAXON_ID), desc=f"{country} species", unit="taxa"):
            taxon = row.get("taxon") or {}
            tid = taxon.get("id")
            cnt = row.get("count", 0)
            if not tid or cnt <= 0:
                continue
            counts[tid] += cnt
            taxon_info.setdefault(tid, taxon)

    if not counts:
        raise SystemExit("No fish found! That seems unlikely. Check the taxon ID.")

    # 3) Filter down to our Top-N leaderboard
    top_species = [tid for tid, _ in counts.most_common(TOP_SPECIES)]
    print(f"\nTop {TOP_SPECIES} fish to download:")
    for i, tid in enumerate(top_species, 1):
        t = taxon_info[tid]
        name = t.get("preferred_common_name") or t.get("name")
        print(f"  {i:2d}. {name} (ID: {tid}, Observations: {counts[tid]})")

    # 4) The big download loop
    saved_total = 0
    per_species_saved = collections.Counter()

    print("\nStarting the download marathon…")
    for rank, tid in enumerate(top_species, 1):
        t = taxon_info[tid]
        common = t.get("preferred_common_name") or ""
        sci = t.get("name") or "Unknown_Fish"
        folder = sanitize(f"{common or sci}__{tid}")
        species_dir = OUT_DIR / folder

        # Decide if we even need to work on this species
        existing = count_existing_images(species_dir)
        if SPECIES_EXISTING_MODE == "skip" and existing >= MIN_EXISTING_TO_SKIP:
            print(f"\n[{rank}/{len(top_species)}] {common or sci} — Found {existing} images, skipping.")
            continue

        per_species_saved[tid] = existing
        if existing >= PER_SPECIES_LIMIT:
            print(f"\n[{rank}/{len(top_species)}] {common or sci} — Already at limit ({existing}), skipping.")
            continue

        print(f"\n[{rank}/{len(top_species)}] {common or sci} — Need more images (current: {existing}/{PER_SPECIES_LIMIT})")
        
        try:
            for country, pid in place_ids.items():
                if per_species_saved[tid] >= PER_SPECIES_LIMIT:
                    break
                
                desc = f"Fetching {common or sci} from {country}"
                for obs in tqdm(fetch_observations(pid, tid), desc=desc, unit="obs"):
                    if per_species_saved[tid] >= PER_SPECIES_LIMIT:
                        break
                    
                    photos = obs.get("photos") or []
                    if FILTER_OPEN_LICENSES:
                        photos = [p for p in photos if (p.get("license_code") or "").upper() in OPEN_PHOTO_LICENSES]
                    
                    if not photos:
                        continue

                    for p in photos:
                        if per_species_saved[tid] >= PER_SPECIES_LIMIT:
                            break
                        
                        photo_id = p.get("id") or p.get("uuid") or str(int(time.time()*1000))
                        out_path = species_dir / f"{obs['id']}_{photo_id}.jpg"
                        
                        if out_path.exists():
                            continue # Already have this exact file
                        
                        if download_any_size_photo(p, out_path):
                            per_species_saved[tid] += 1
                            saved_total += 1
                            if saved_total >= MAX_TOTAL:
                                break
                    if saved_total >= MAX_TOTAL:
                        break
                if saved_total >= MAX_TOTAL:
                    break
        except KeyboardInterrupt:
            print("\n⏸️ Paused! You can run the script again later to resume.")
            break

        print(f"  → Progress: {per_species_saved[tid]} images in folder.")

        if saved_total >= MAX_TOTAL:
            print("Reached the global image limit. Stopping here.")
            break

    # 5) Finale: Show off what we got
    print(f"\nall done! Total new images saved: {saved_total}")
    print(f"Data is waiting for you at: {OUT_DIR.resolve()}")

    # Display a quick leaderboard of the classes we filled up
    species_dirs = [d for d in OUT_DIR.iterdir() if d.is_dir()]
    species_dirs.sort(key=lambda p: len(list(p.glob('*.jpg'))), reverse=True)
    print("\nTop dataset classes:")
    for d in species_dirs[:12]:
        n = len(list(d.glob('*.jpg')))
        print(f"  {d.name}: {n}")

    # Visual proof: Generate a small grid of random samples
    samples = []
    for d in species_dirs[:8]:
        imgs = list(d.glob("*.jpg"))
        if imgs:
            samples.append((d.name, random.choice(imgs)))
    
    if samples:
        cols = min(4, len(samples)); rows = math.ceil(len(samples)/cols)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(3.0*cols, 3.0*rows))
        for i,(name,path) in enumerate(samples,1):
            img = Image.open(path)
            plt.subplot(rows, cols, i)
            plt.imshow(img); plt.title(name[:22]); plt.axis("off")
        plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()