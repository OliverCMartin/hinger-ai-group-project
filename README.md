# Hinger AI Group Project

## 1. Project Overview

This project is about using Game Theory, Search Algorithms, and Computer Vision (in the form of gesture recognition using the American Sign Language (ASL) alphabet) to create a game that can be played against AI and Human opponents without physically interacting with the system.

The system includes:
- An implementation of the 'Hinger Game' and its rules.
- AI decision-making using search algorithms Mini-Max, Alpha-Beta and MCTS.
- A GUI using tkinter displaying live game state and webcam feed + prediction.
- Hand tracking and landmark extraction using MediaPipe.
- ASL letter classification using machine learning.
- Training and optimisation of classification models.

## 2. Project Structure

Current Project overview of the folder structure and their related files:

### `main/`

Contains the main bulk of decision making, AI learning and Computer Vision for the project. All programmed in python.

| File | Description |
|---|---|
| `a1_state.py` | Implements the Hinger game state and game rules. |
| `a2_agent.py` | Implements the AI agent and decision-making algorithms. |
| `a3_game.py` | Runs the standard Hinger game. |
| `a3_advGame.py` | Implements the advanced game using hand gesture recognition. |
| `agent_performance.py` | Tracks agent performance with nodes visited counter |
| `benchmark_agents.py` | Benchmarks 2 agents on variety of metrics across a number of games and saves resulting data to CSV |
| `benchmark_agents_depth.py` | Benchmarks agent against a baseline on variety of metrics across a range of depths and saves resulting summary to CSV |
| `camera.py` | Handles camera functionality, as well as live demo testing of the Hand and Gesture Recognition. |
| `collect_images.py` | Collects ASL hand gesture images using a webcam, formatting and saving the images as specified. |
| `data_analysis.py` | Examines and displays the distribution of images across the dataset, recording invalid entries and duplicates + statistics for each landmark. |
| `data_preprocessing.py` | Creates new cleaned landmarks dataset by stripping invalid rows, duplicates and failed detections. |
| `decision_tree.py` | Contains the Decision Tree classifier |
| `feature_engineering.py` | Analyses feature importance of landmarks and orders them in descending order, saves output as png graph. |
| `feature_selection.py` | Analyses and selects the top 40 features with most influence and saves them to CSV. |
| `feature_selector.py` | Calculates feature importance using Random Forest and returns array of selected features. |
| `gui.py` | Provides tkinter GUI with setup, game (with optional webcam feed frame) and game-over screens. |
| `hand_tracking.py` | A class made to detect hands and extract landmarks using MediaPipe. |
| `knn.py` | Implements the k-Nearest Neighbours classifier. |
| `knn_model.py` | Implements the k-Nearest Neighbours classifier with tuned feature importance limited to top 40 features. |
| `processing_images.py` | Extracts hand landmarks from collected images. |
| `random_forest.py` | Contains Random Forest classifier |
| `training_and_optimisation.py` | Trains, evaluates and optimises the machine learning classifiers. |

### `data/`

Contains the collected images and processed feature and landmark data for the hand images.

- `images/` – Contains the collected ASL hand gesture images, organised into folders for each letter A–Z.
- `test_images/` - Contains unseen ASL hand gesture images, organised into folders for each letter A-Z.
- `processed/landmarks.csv` – Contains the extracted hand landmark coordinates and their corresponding labels. Stored in a .csv file.

### `models/`
Contains saved .joblib classifiers

### `results/`
Contains evaluation charts, confusion matrices, agent benchmark CSVs

## 3. Requirements

The project uses Python 3.12.

The following Python libraries are required:

- OpenCV ('opencv-python')
- MediaPipe ('mediapipe')
- NumPy ('numpy')
- sklearn ('scikit-learn')
- joblib ('joblib')
- tkinter ('tkinter') (default library)
- pillow ('pillow')
- matplotlib ('matplotlib')

A webcam is required for image collection and live hand gesture recognition.

## 4. Installation

1. Download and extract the project ZIP file.
2. Open a terminal in the extracted project directory.
3. Create a Python virtual environment:

   ```bash
   python3 -m venv venv
   ```

4. Activate the virtual environment.

   **macOS / Linux:**
   ```bash
   source venv/bin/activate
   ```

   **Windows:**
   ```bash
   venv\Scripts\activate
   ```

5. Install the required Python libraries:

   ```bash
   pip install opencv-python mediapipe numpy scikit-learn joblib pillow matplotlib
   ```

## 5. Dataset

The system uses images of American Sign Language (ASL) hand gestures representing the letters A–Z.

The images are stored in separate folders inside `data/images/`.

The `processing_images.py` script uses Google's MediaPipe to extract 21 hand landmarks from each image. Each landmark contains x, y and z coordinates, producing a 63-dimensional feature vector.

The extracted features and their corresponding letter labels are stored in:

`data/processed/landmarks.csv`

## 6. Running the Project

Run the following commands from the project root directory.

### Collecting ASL images

To collect images using a webcam:

```bash
python main/collect_images.py
```

How to use:
1. Select a letter on your keyboard
2. Make the corresponding letter in ASL with your right hand, making sure the camera can clearly see your entire hand
3. Use Spacebar with your other hand to take the image
4. Orient your hand in different positions and depths and continue taking images until all 10 images are gathered.

### Processing images

To extract hand landmarks from the collected images:

```bash
python main/processing_images.py
```
```bash
python main/data_preprocessing.py
```

### Training and optimising classifiers

To train and evaluate the machine learning classifiers:

```bash
python main/training_and_optimisation.py
```

### Running the Hinger game

To run the standard Hinger game:

```bash
python main/a3_game.py
```

To run the advanced Hinger game:

```bash
python main/a3_advGame.py
```

## 7. Using the System

Once a3_advGame.py is run, the menu will appear.
Using the drop-downs you can choose the types of the two players (human or one of the 3 AI algorithms). 
Then when ready to start press the Play button and the game board and camera will appear.
For human turns: Choose one of the active cells on the board to remove - active cells have a letter in them. 
To input your choice, hold the ASL sign that corresponds to the letter in the cell up to the camera for 1.5 seconds.
The ASL sign for Z can be used to end the game early.
The AIs take their turns automatically with no human input needed.
Once the game has ended, you can either press Menu to return to the menu and be able to change the player types or press Again to play again with the same player types.

## 8. Known Limitations

- For this project we gathered 1040 images. 40 per letter, 26 letters. This is a relatively small amount of training data to produce a consistently accurate program.
- Static hand poses only (no motion tracking for dynamic ASL letters J and Z).
- Single-threaded AI search can briefly freeze the tkinter GUI at higher search depths.
- Best accuracy requires a plain background, consistent lighting, and user using right hand (matching training capture setup)
