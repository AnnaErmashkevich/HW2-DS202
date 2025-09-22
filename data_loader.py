import pandas as pd

def load_data(path):
    if path.endswith(".csv"):
        try:
            df = pd.read_csv(path, sep=";")  # у вас, скорее всего, ; как разделитель
        except Exception:
            df = pd.read_csv(path)  # fallback
    elif path.endswith(".xlsx"):
        df = pd.read_excel(path)
    elif path.endswith(".json"):
        df = pd.read_json(path)
    else:
        raise ValueError("Неподдерживаемый формат")
    print(f"Успешно загружено: {df.shape[0]} строк и {df.shape[1]} столбцов")
    return df
