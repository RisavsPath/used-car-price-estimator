# Setup

## Windows, automatic

1. Install [Python 3.12 or newer](https://www.python.org/downloads/). Tick **"Add python.exe to PATH"** in the installer.
2. Get the code with **Code > Download ZIP** on GitHub and extract it, or run:
   ```
   git clone https://github.com/RisavsPath/used-car-price-estimator.git
   ```
3. Double-click **`setup.bat`**. It checks Python, installs the packages, trains the model and opens the app.

After that, use **`run.bat`**. It works offline.

## Windows, macOS or Linux, by hand

```
python -m pip install -r requirements.txt
python main.py
```

The model is trained on the first launch. On Linux, Tkinter may be a separate package: `sudo apt install python3-tk`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `python` is not recognised | Reinstall Python with "Add python.exe to PATH" ticked, then open a new window |
| An error while loading the model after a package update | Delete `models/car_price_model.joblib`; the app trains a new one |
