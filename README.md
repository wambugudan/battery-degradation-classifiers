# COEN 480: battery degradation classifiers

Two independent studies of the Oxford Battery Degradation Dataset 1 for the COEN 480 Machine Learning course project.

| Folder | Question |
|---|---|
| [`project/`](project/) | Version A. Which health class (healthy, aged, end-of-life) is a cell in, judged from the first 100 mAh of a 1C discharge? |
| [`project_B/`](project_B/) | Version B. Will a cell reach end of life (80 % capacity) within the next 1,500 drive cycles, judged from a 5-minute discharge test plus the change since the previous test? |

Each folder has its own README with setup and run instructions, plus its code, results, paper, poster and presentation notes.

## Data
The dataset is not stored here (254 MB). Download `Oxford_Battery_Degradation_Dataset_1.mat` from the Oxford Research Archive
(Birkl, C. R., 2017, doi:10.5287/bodleian:KO2kdmYGg) and place it in the repository root, or set `BATTERY_MAT` to its path.
The data are released by the University of Oxford under the Open Database License; please cite the dataset and
C. R. Birkl, "Diagnosis and Prognosis of Degradation in Lithium-Ion Batteries", PhD thesis, University of Oxford, 2017.
