import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
le = LabelEncoder()
scaler = StandardScaler()


path = "./train.csv"
df = pd.read_csv(path)
# Tratamento de dados ausentes

df['Age'].fillna(df['Age'].mean(), inplace=True)

df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Dados Catégoricos
df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# Padronização 

numerical_features = ['Age', 'Fare', 'SibSp', 'Parch']
df[numerical_features] = scaler.fit_transform(df[numerical_features])


# Análise descritiva 

print("="*5 + "Estatísticas descritivas" + "=" *5)
print(df.describe())

print("\n=== Frequências ===")
print("Sobreviventes:\n", df['Survived'].value_counts())
print("Classes:\n", df['Pclass'].value_counts())
print("Sex:\n", df['Sex'].value_counts())
print("Embarque:\n", df['Embarked'].value_counts())

# Média, moda e mediana de Age e Fare
print("\nMédia de idade:", df['Age'].mean())
print("Mediana de idade:", df['Age'].median())
print("Moda de idade:", df['Age'].mode()[0])
print("Média da tarifa:", df['Fare'].mean())
print("Mediana da tarifa:", df['Fare'].median())
print("Moda da tarifa:", df['Fare'].mode()[0])

# 5. Visualização de dados
# =========================

# Histograma de Idade
plt.hist(df['Age'], bins=20, color='skyblue', edgecolor='black')
plt.title("Distribuição de Idade")
plt.xlabel("Idade")
plt.ylabel("Frequência")
plt.show()

# Gráfico de dispersão Age x Fare colorido por Survived
plt.scatter(df['Age'], df['Fare'], c=df['Survived'], cmap='bwr', alpha=0.7)
plt.title("Dispersão: Idade x Tarifa")
plt.xlabel("Idade")
plt.ylabel("Tarifa")
plt.show()

# Gráfico de pizza de Sobrevivência
df['Survived'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['red','green'])
plt.title("Sobrevivência")
plt.ylabel("")
plt.show()

# Gráfico de caixas (boxplot) por classe e idade
df.boxplot(column='Age', by='Pclass', grid=False, patch_artist=True)
plt.title("Distribuição de Idade por Classe")
plt.suptitle("")
plt.xlabel("Classe")
plt.ylabel("Idade")
plt.show()