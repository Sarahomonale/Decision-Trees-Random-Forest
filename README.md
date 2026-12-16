# Decision-Trees-Random-Forest
Decision Trees &amp; Random Forests - House Prices




# Decision Trees & Random Forests - House Prices

Predict if a house is expensive (1) or not expensive (0) using Decision Trees and Random Forests.

## Dataset
File: `house_prices_simple.csv`
- 12 houses, 5 columns
- `size_m2`: size in square meters
- `num_rooms`: number of rooms
- `distance_city_km`: distance to city center
- `price`: house price
- `expensive`: target (1 = expensive, 0 = not expensive)

## What I Did

### Part 1 - Data Exploration
Loaded the CSV with pandas.
- Shape: (12, 5)
- 6 houses not expensive, 6 houses expensive
- Mean price: 301,666
- Mean size: 95.4 m2

### Part 2 - Decision Tree
- Split data into X (features) and y (target)
- Split into train (8 houses) and test (4 houses) with `test_size=0.33, random_state=42`
- Trained `DecisionTreeClassifier`
- **Accuracy: 1.0 (4/4 correct)**
- The tree learned 1 question: `size_m2 <= 95`
- Houses <= 95 m2 = not expensive, Houses > 95 m2 = expensive

### Part 3 - Random Forest
- Trained `RandomForestClassifier(n_estimators=100)`
- **Accuracy: 1.0 (4/4 correct)**
- Random Forest = 100 trees voting together
- Most important feature: `size_m2`, then `price` and `distance_city_km`, least important: `num_rooms`

### Bonus
Tried different parameters:
- `max_depth=1` vs `max_depth=5` for Decision Tree
- `n_estimators=10` vs `n_estimators=200` for Random Forest
- Accuracy stayed 1.0 because the data is very clean and size alone separates the two groups.

## What I Learned
- Decision Tree = one flowchart with yes/no questions
- Random Forest = many trees voting, usually more stable
- Train/test split tests the model on houses it has never seen
- Feature importance shows which column helped the most

## How to Run
```bash
pip install pandas scikit-learn matplotlib
jupyter notebook
