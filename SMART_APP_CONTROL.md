# Auto-labelling blocked by Windows Smart App Control

On Windows 11, **Smart App Control** (SAC) can stop Bionics Lab Cut's auto-labelling from running. Everything else in the app still works: conversion, frame-numbered videos, review, marking, correcting and analysis. Only the step that runs DeepLabCut fails.

## How to recognise it

- In the Jobs panel, or on the recording, the auto-label job fails with:
  ```
  [WinError 4551] An Application Control policy has blocked this file
  ```
- `label_log.txt` in the recording folder is empty: the labelling worker never started.
- Windows Security may show a notification such as "Part of this app has been blocked".
- Running the DeepLabCut environment's Python by hand fails the same way:
  ```powershell
  & "$env:USERPROFILE\miniconda3\envs\DEEPLABCUT\python.exe" --version
  ```
  This prints `Program 'python.exe' failed to run: An Application Control policy has blocked this file`.
- To check whether SAC is on, open **Windows Security → App & browser control → Smart App Control**, or run:
  ```powershell
  (Get-MpComputerStatus).SmartAppControlState
  ```
  This prints `On`, `Evaluation` or `Off`.
- To see the exact file that was blocked, open **Event Viewer → Applications and Services Logs → Microsoft → Windows → CodeIntegrity → Operational** and look for events 3033 and 3077 naming `...\envs\DEEPLABCUT\python.exe`.

## Why it happens

The app runs DeepLabCut in its own conda environment (`settings.json → dlc_python`). Conda's `python.exe` is **not digitally signed**. SAC allows unsigned programs only if Microsoft's cloud service considers them "known safe". That verdict can change without warning: the same environment worked on one day and was blocked a few days later, with nothing changed on the computer.

The block can also be **intermittent**: on one batch the same `python.exe` was refused for two recordings and allowed for the others seconds later. The app therefore retries a refused start automatically (7 tries over about 8 minutes, shown on the recording) and only fails the recording if Windows keeps refusing. If it still fails, use one of the fixes below.

So the problem isn't in Bionics Lab Cut or in the model. Windows is refusing to start that one program.

Related: copying ("cloning") a conda environment makes this worse. Copied `.pyd`/`.dll` files are blocked too, so don't clone the DeepLabCut environment; create it fresh.

## How to get it running

Pick **one** of the options below. They are listed from least to most invasive.

### Option 1: run DeepLabCut from a signed Python (keeps SAC on)

The Python installer from python.org **is** signed, and so is the `python.exe` inside a virtual environment made from it. Installing DeepLabCut into such a virtual environment usually avoids the block.

1. Install **Python 3.10 or 3.11 (64-bit)** from https://www.python.org/downloads/windows/ (DeepLabCut 3 supports these).
2. Create a virtual environment and install DeepLabCut with a CUDA build of PyTorch:
   ```powershell
   py -3.11 -m venv "$env:USERPROFILE\dlc_venv"
   & "$env:USERPROFILE\dlc_venv\Scripts\python.exe" -m pip install --upgrade pip
   & "$env:USERPROFILE\dlc_venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   & "$env:USERPROFILE\dlc_venv\Scripts\python.exe" -m pip install "deeplabcut>=3"
   ```
   Pick the CUDA version (`cu128` above) that matches your NVIDIA driver; see https://pytorch.org/get-started/locally/.
3. Check that it runs and sees the GPU:
   ```powershell
   & "$env:USERPROFILE\dlc_venv\Scripts\python.exe" -c "import torch, deeplabcut; print(torch.cuda.is_available())"
   ```
4. In `settings.json`, point the app at it. Leave `cuda_torch_dir` empty, because this environment already has CUDA PyTorch:
   ```json
   "dlc_python": "C:/Users/YOU/dlc_venv/Scripts/python.exe",
   "cuda_torch_dir": ""
   ```
5. Restart Bionics Lab Cut and press **Retry** (or re-run auto-label) on the failed recordings.

If step 3 still reports an Application Control error, SAC is blocking one of the installed libraries. Use option 2 or 3.

### Option 2: reinstall Python inside the existing conda environment

A freshly downloaded copy of the interpreter is sometimes accepted again:
```powershell
conda install -n DEEPLABCUT --force-reinstall python
```
Then repeat the `--version` check from **How to recognise it**. This may not help, because the new copy can be the same unsigned file.

### Option 3: turn Smart App Control off

**Windows Security → App & browser control → Smart App Control settings → Off.**

This removes the block for every program, so it is a security trade-off for the whole computer. Decide it yourself, or with your IT department on a managed lab computer. On some Windows 11 versions, SAC cannot be switched back on afterwards without resetting Windows.

## After fixing

- Re-run auto-labelling on the recordings that failed: open the recording and press **Retry**, or use the auto-label action.
- Labels are the same whichever Python runs DeepLabCut, as long as the same model (`model/hindlimb-refit4`) is used.
