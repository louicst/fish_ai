# Fish AI

> An AI-powered fish species classifier that identifies your catch from images

## Description

Fish AI is a machine learning application that uses computer vision to identify fish species from photographs. Simply provide an image of your catch, and the AI will tell you what fish you've caught.

**Current scope**: Due to computational limitations, this model is currently trained exclusively on fish species from the Mediterranean Sea.

## Features

- Accurate fish identification for Mediterranean species
- Image-based recognition that works with photos of your catch
- Machine learning powered classification system
- Simple Python scripts for training and prediction

## Quick Start

### Prerequisites

- Python 3.x
- Required libraries (see `train_aai.py` and `predicting.py` for dependencies)

### Installation

```bash
git clone https://github.com/louicst/fish_ai.git
cd fish_ai
```

### Usage

#### Training the Model

To train the AI model with your own dataset:

```bash
python train_aai.py
```

#### Making Predictions

To identify a fish from an image:

```bash
python predicting.py
```

The script will process your image and return the predicted fish species.

#### Testing the Database

To test the database functionality:

```bash
python testing_db.py
```

## Project Structure

```
fish_ai/
├── artifacts/          # Model artifacts and saved files
├── train_aai.py       # Training script for the AI model
├── predicting.py      # Prediction script for fish identification
├── testing_db.py      # Database testing utilities
├── my_catch.png       # Example fish image 1
├── my_catch2.png      # Example fish image 2
└── README.md          # Project documentation
```

## Example Results

Check out `my_catch.png` and `my_catch2.png` for examples of Mediterranean fish images that the AI can identify.

## How It Works

1. **Training Phase**: The model is trained on a dataset of labeled Mediterranean fish images using `train_aai.py`
2. **Feature Extraction**: The AI learns to recognize distinctive features of different fish species
3. **Prediction**: When given a new image, the model analyzes it and predicts the most likely species
4. **Output**: The system returns the identified fish species with confidence scores

## Model Details

- The model artifacts are stored in the `artifacts/` directory
- Training data focuses exclusively on Mediterranean Sea fish species
- The system uses image preprocessing for optimal recognition accuracy
- Model parameters can be customized in the training script

## Limitations

- Currently limited to Mediterranean fish species due to computational constraints
- Requires clear images for optimal accuracy
- May not perform well on fish species outside the Mediterranean region

## Contributing

Contributions are welcome! Whether it's:
- Adding support for more Mediterranean fish species
- Improving model accuracy
- Enhancing the user interface
- Fixing bugs or improving documentation

Feel free to open issues or submit pull requests.

## Troubleshooting

If you encounter issues:
- Ensure all dependencies are properly installed
- Check that image files are in supported formats (PNG, JPG)
- Verify that the model artifacts are present in the `artifacts/` directory
- Make sure your Python version is compatible (3.x recommended)
- Confirm that the fish in your image is from the Mediterranean Sea

## Future Improvements

- Expand to other regional fish species as computational resources allow
- Implement a web interface
- Add confidence score visualization
- Create a mobile app version
- Expand the training dataset with more Mediterranean species

## License

This project is open source and available for use and modification.

## Author

**louicst**

- GitHub: [@louicst](https://github.com/louicst)
- Repository: [fish_ai](https://github.com/louicst/fish_ai)
