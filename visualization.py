import matplotlib.pyplot as plt

def plot_histogram(df, column):
    #Гистограмма
    plt.hist(df[column].dropna(), bins=30)
    plt.title(f'Гистограмма: {column}')
    plt.show()

def plot_scatter(df, x_col, y_col):
    #Диаграмма рассеяния
    plt.scatter(df[x_col], df[y_col], alpha=0.5)
    plt.title(f'{y_col} vs {x_col}')
    plt.show()