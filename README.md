# Well Integrity Visualizer (Multi-Finger Caliper)

Interactive **Multi-Finger Caliper (MFC)** wellbore integrity log visualization tool built for the **Department of Petroleum Engineering, University of Kirkuk**.

## Features

- Reads industry-standard **LAS** well log files via `lasio` (and includes a synthetic 24-finger demo dataset with simulated casing collars and corrosion pits).
- Multi-track interactive Plotly visualization of Gamma Ray (`GR`) alongside individual caliper finger radii (`FING01`–`FING24`) over selectable depth intervals.

## Tech Stack

- Python, Streamlit, `lasio`, Pandas, NumPy, Plotly

## Getting Started

```bash
pip install -r requirements.txt
streamlit run Well_Integrity.py
```

---

## Author & License

**Omar Yilmaz** — Department of Petroleum Engineering, University of Kirkuk ([GitHub](https://github.com/Omar-Yilmaz))  
Licensed under the [MIT License](./LICENSE).
