import pandas as pd

# Load the .data file (no headers)
df = pd.read_csv('/Users/Caleb/Downloads/mushroom/agaricus-lepiota.data', header=None)

# Add column names from the .names file
columns = [
    'class', 'cap-shape', 'cap-surface', 'cap-color', 'bruises', 'odor',
    'gill-attachment', 'gill-spacing', 'gill-size', 'gill-color',
    'stalk-shape', 'stalk-root', 'stalk-surface-above-ring',
    'stalk-surface-below-ring', 'stalk-color-above-ring',
    'stalk-color-below-ring', 'veil-type', 'veil-color', 'ring-number',
    'ring-type', 'spore-print-color', 'population', 'habitat'
]
df.columns = columns

print(df.head())



from sklearn.preprocessing import One_hot_

df_encoded = df.copy()

le = LabelEncoder()

# Loop through all columns and apply label encoding
for col in df_encoded.columns:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Show the encoded data
df_encoded



X = df.drop('class', axis=1)
y = df['class']

# One-hot encode 

X_encoded = pd.get_dummies(X)
X_encoded = X_encoded.astype(int)
y_encoded = pd.get_dummies(y)
y_encoded = y_encoded.astype(int)
y_encoded



odor_class_counts = df.groupby(['odor', 'class']).size().unstack(fill_value=0)

odor_labels = odor_class_counts.index
x = range(len(odor_labels))

plt.figure(figsize=(10,6))
plt.bar(x, odor_class_counts['e'], label='Edible', color='green')
plt.bar(x, odor_class_counts['p'], label='Poisonous', color='red')

plt.xticks(ticks=x, labels=odor_labels)
plt.xlabel('Odor Type')
plt.ylabel('Number of Mushrooms')
plt.title('Odor vs Class (Edible or Poisonous)')
plt.legend()
plt.tight_layout()
plt.show()



from sklearn.model_selection import train_test_split
from sklearn import tree
model = tree.DecisionTreeClassifier()

X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.1, random_state=42)
X_train


model.fit(X_train, y_train)
model.score(X_test, y_test)
