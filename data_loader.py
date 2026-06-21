import pandas as pd
import json


def load_data(excel_path, json_path):
    df = pd.read_excel(excel_path, sheet_name="Raw data")

    with open(json_path, "r", encoding="utf-8") as f:
        neighbours = json.load(f)

    df = df.rename(columns={
        'Область': 'region',
        'Початок': 'start_time',
        'Кінець': 'end_time',
        'Тривалість (хв)': 'duration_min'
    })

    if 'Column1' in df.columns:
        df = df.drop(columns=['Column1'])

    df['start_time'] = pd.to_datetime(df['start_time'])
    df['end_time'] = pd.to_datetime(df['end_time'])

    df['region'] = (
        df['region']
        .str.replace(' oblast', '', regex=False)
        .str.replace(' rayon', '', regex=False)
    )

    df['date'] = df['start_time'].dt.date

    return df, neighbours