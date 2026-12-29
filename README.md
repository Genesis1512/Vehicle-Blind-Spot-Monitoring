# Vehicle Blind Spot Monitoring System

A computer vision-based vehicle blind spot monitoring system built using Python and OpenCV. The project tracks a selected vehicle, detects nearby vehicles, identifies potential blind spot entries, and generates an annotated output video along with an Excel report.

## Features

- **Main Vehicle Tracking:** Uses the CSRT tracker to track a manually selected vehicle.
- **Vehicle Detection:** Uses background subtraction and contour detection to identify surrounding vehicles.
- **Bike Classification:** Applies contour area and aspect ratio to identify potential bikes.
- **Blind Spot Detection:** Creates dynamic triangular blind spot regions based on the main vehicle's direction of movement.
- **Vehicle Tracking IDs:** Assigns IDs to detected vehicles and matches them across frames using centroid distance.
- **Entry Monitoring:** Records the time vehicles spend inside blind spot regions.
- **Live Visualization:** Displays detected vehicles, tracking boxes, blind spot regions, and entry counts.
- **Excel Reporting:** Generates an Excel report containing vehicle IDs, blind spot duration, blind spot areas, and timestamps.
- **Stop Control:** Press `Q` or `ESC` to stop tracking.

## Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- OpenPyXL

## Project Structure

```text
Vehicle-Blind-Spot-Monitoring/
│
├── main.py
├── data/
│   └── slownew025.mp4
│
├── outputs/
│   ├── tracked_output.mp4
│   └── blind_spot_report.xlsx
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Vehicle-Blind-Spot-Monitoring
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Place the input video `slownew025.mp4` inside the `data/` directory.

## Running the Project

Execute:

```bash
python main.py
```

Select the main vehicle when the ROI selection window appears.

The system will then start tracking and monitoring blind spot regions.

Press `Q` or `ESC` to stop the tracking process.

## Output

The system generates the following files inside the `outputs/` directory:

**1. Tracked Video — `tracked_output.mp4`**

Contains annotated frames showing:
- Main vehicle tracking.
- Detected surrounding vehicles.
- Vehicle tracking IDs.
- Blind spot regions.
- Blind spot entry count.

**2. Excel Report — `blind_spot_report.xlsx`**

Contains:
- Vehicle ID
- Time in Blind Spot (seconds)
- Blind Spot Area(s)
- Entry Time in Video (seconds)
- Entry Timestamp
- Exit Timestamp

The Excel report is overwritten with the latest execution's results each time the program runs.

## Notes

- The main vehicle must be selected manually when the program starts.
- Detection and classification are based on traditional computer vision techniques.
- Detection accuracy can vary depending on lighting, camera angle, traffic density, and video quality.
- The input video is not included in the repository and must be provided separately.

## Future Improvements

- Deep learning-based vehicle detection.
- Improved multi-object tracking.
- More robust vehicle classification.
- Real-time camera integration.
- Enhanced blind spot risk analysis.