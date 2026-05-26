import pandas as pd
import os

target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)


def save_file(file, df):

    target_path = os.path.join(os.getcwd(), "data")

    file_destination = os.path.join(target_path, f"{file}.csv")

    df.to_csv(file_destination, index=False)



