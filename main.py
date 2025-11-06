import pandas as pd
import matplotlib.pyplot as plt
import seaborn as s
from sklearn.datasets import load_iris 

def iris_plots():

    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species']= iris.target_names[iris.target]
    df.columns = ['Sepal Length (cm)', 'Sepal Width (cm)', 'Petal Length (cm)', 'Petal Width (cm)', 'Species']

    plt.figure(figsize=(10,10))
    s.pairplot(df, hue="Species", diag_kind="kde", palette="viridis")
    plt.suptitle("Iris Features Relationships", y=1.02)
    plt.savefig('iris_pair_plot.png')
    plt.close()

    fig, axes = plt.subplots(2,2,figsize=(14,12))
    fig.suptitle('Species Comparison', fontsize=16)
    
    s.boxplot(ax=axes[0,0], x="Species", y="Petal Length (cm)", data=df, palette='Set2')
    axes[0,0].set_title('Petal Length Distribution')

    s.histplot(ax=axes[0, 1], data=df, x="Sepal Width (cm)", kde=True, hue='Species', palette='viridis', multiple="stack")
    axes[0,1].set_title('Sepal Width Distribution')

    s.violinplot(ax=axes[1,0], x="Species", y="Sepal Length (cm)", data=df, palette='coolwarm')
    axes[1,0].set_title('Sepal Length Distribution')

    corr_matrix = df.drop('Species', axis=1).corr()
    s.heatmap(corr_matrix, ax=axes[1,1], annot=True,cmap="coolwarm", fmt=".2f", linewidths=0.5, linecolor='black')
    axes[1,1].set_title('Correlation Heatmap of Iris Features')

    plt.tight_layout(rect=[0,0.03,1,0.98])
    plt.savefig('iris_detailed_distributions.png')
    plt.close()

    plt.figure(figsize=(8,6))
    s.scatterplot(x='Petal Length (cm)', y='Petal Width (cm)', hue='Species', data=df, palette='dark', s=100)
    plt.title('Petal Length vs. Petal Width')
    plt.xlabel('Petal Length (cm)')
    plt.ylabel('Petal  Width (cm)')
    plt.legend(title='Species')
    plt.savefig('iris_petal_scatter_plot.png')
    plt.close()
if __name__ == '__main__':
    iris_plots()


    