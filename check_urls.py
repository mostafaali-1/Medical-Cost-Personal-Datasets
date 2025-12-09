import urllib.request
import pandas as pd
import io

urls = [
    "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv",
    "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/dataset.csv"
]

for url in urls:
    try:
        response = urllib.request.urlopen(url)
        print(f"{url}: {response.getcode()}")
        # Read first line to check columns
        content = response.read().decode('utf-8')
        df = pd.read_csv(io.StringIO(content), nrows=1)
        print(f"Columns: {df.columns.tolist()}")
    except Exception as e:
        print(f"{url}: {e}")
