# Expression Lab

Train a personal expression classifier from webcam snapshots or existing photos. Everything runs on your computer. The first setup needs internet to install Python packages. No GPU, account or API key is required.

## Green facial tracking

Choose Start camera to see contours before training. The Green lines menu switches between Contours (eyes, eyebrows, lips, nose and jaw), Full mesh (adds triangles), and Off. After training, choose Live test to see the expression label at the same time. Test photo shows lines on a still image too.

The overlay runs locally in the browser. It never enters the training images. The original SVM still classifies expressions. Its detector and the overlay tracker can disagree on difficult poses. Use a front-facing pose in good light. If the lines are unavailable, try Chrome or Edge with graphics acceleration enabled. You can continue to train and predict with the lines off.

**Upgrading from ExpressionLab** — Stop both apps. Copy your original private folder, including classifier.xml if available, next to this project's START.bat before the first launch. Keep the original folder as a backup. Do not copy .venv. Python 3.11 x64 works with the new launcher.

The unchanged @mediapipe/face_mesh 0.4.1633559619 browser package from https://www.npmjs.com/package/@mediapipe/face_mesh is included under static/mesh with its Apache 2.0 license. No Python MediaPipe installation is needed.

## Windows quick start

1. Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/ if needed. Enable **Add Python to PATH** during installation. VS Code alone does not install Python.
2. Extract the ZIP to a writable folder. Open the ExpressionLab-AI folder containing START.bat in VS Code.
3. Choose Terminal > New Terminal and run `.\START.bat`. You can also double-click START.bat in File Explorer. It creates .venv, installs the dependencies on first use and opens a local browser tab.
4. Keep the terminal open. If the tab does not open, copy the complete 127.0.0.1 address printed in the terminal into Chrome or Edge.
5. Close the tab and press Ctrl+C in the terminal to quit. Run the same launcher next time. The model reloads automatically.

## Your first experiment

- Select **Happy**, click **Start camera**, allow access and smile. Click **Capture** for each example. Alternatively use **Import photos** and select several JPG or PNG files of the same expression. Use one clearly visible face per image, under 16 MB.
- Repeat for **Sad** and **Funny**. For Funny, pick one repeatable pose such as puffed cheeks. Add **Neutral**, **Angry** or **Surprised** if desired.
- Use at least 10 accepted images per used label and two or more labels. Aim for 30–50 each. Keep counts similar. Use slightly different angles and lighting for every label. Avoid taking all smiles in one room and all frowns in another.
- Click **Train model**. Then try **Live test** or **Test photo**. Testing a file stops the webcam. The result is the closest learned pose, even if the actual pose is unfamiliar. A label cannot establish how someone feels.
- To measure accuracy, reserve 10 fresh photos per label from a different session. Use Test photo for each without importing them. Divide correct predictions by total tests and multiply by 100. Track missed face detections separately.
- Click **Remove last sample** to undo an addition for the selected label. Retrain after changing the dataset. The old model stays active until you retrain.

## What the code does

- app.py serves templates/index.html only on the local loopback address. Camera frames are processed locally. Only Capture and Import photos save training crops.
- engine.py finds a frontal face with OpenCV's bundled Haar cascade, resizes it to 80 by 80 grayscale pixels, improves local contrast and calculates Histograms of Oriented Gradients (HOG). These describe local edges, including the mouth and eyes.
- A linear support vector machine (SVM) learns the labels from those features and their mirrored versions. The bundled detector finds faces. You train the expression classifier yourself.
- private/ contains sensitive face crops and classifier.xml. Keep it out of shared folders and public repositories. To reset, stop the app and move private/ outside the project or delete it if you no longer need the data. Your original imported photos are unchanged.

## Manual setup and troubleshooting

In Windows PowerShell, from this folder, you can also run the following commands individually.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe app.py
```

- For F5 debugging, install Microsoft's Python and Python Debugger extensions in VS Code and select the .venv interpreter after setup.
- On macOS or Linux, use python3.12 instead of py -3.12 and .venv/bin/python instead of the Windows executable.
- If Python is missing, install it and restart VS Code. If setup was interrupted, run the manual install command above.
- Camera blocked? Allow camera access for the local site and desktop apps in Windows settings. Close other apps using your camera. You can use file import and testing without a webcam.
- If the detector misses a face, look straight ahead, keep the face fully visible, and use even front lighting. An extreme pose can prevent detection.
- If training is disabled, check every nonempty label. Add missing photos or undo accidental samples.
- test_engine.py uses synthetic shapes to check training, saving, reloading, duplicate rejection and blank frame handling. These checks do not estimate accuracy on your photos.

## Architecture

The browser draws facial contours with MediaPipe. The Python training pipeline uses raw frames, OpenCV face crops, HOG descriptors and a linear SVM. Captured face crops and personal models stay in the ignored private directory.
