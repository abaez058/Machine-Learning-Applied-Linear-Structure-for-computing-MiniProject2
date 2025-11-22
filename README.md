# Machine Learning Assignment: Regression and Clustering

This project implements fundamental machine learning algorithms from scratch, demonstrating both regression and clustering techniques using analytical solutions and practical implementations.

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Part I: Regression](#part-i-regression)
- [Part II: Clustering](#part-ii-clustering)
- [Results](#results)
- [Key Learnings](#key-learnings)

## Overview

This assignment explores two core machine learning paradigms:

1. **Regression Analysis**: Computing optimal parameters using analytical solutions for both univariate and multivariate linear regression
2. **Clustering**: Implementing and understanding the k-means algorithm through manual calculations and practical application on real datasets

## Project Structure

```
├── complete_ml_assignment.py    # Main Python script
├── reg_dataset.json            # Regression dataset (150 samples, 2 features)
├── iris_dataset.json           # Iris flower dataset (150 samples, 4 features)
└── README.md                   # This file
```

## Requirements

- Python 3.7+
- NumPy
- scikit-learn
- SciPy

## Installation

```bash
pip install numpy scikit-learn scipy
```

## Usage

Run the complete assignment:

```bash
python complete_ml_assignment.py
```

The script will execute all four questions sequentially and display results for each part.

## Part I: Regression

### Question 1: Univariate Linear Regression (35 points)

**Objective**: Compute regression parameters θ₀ and θ₁ using the analytical solution.

**Dataset**:
- x = [1, 3, 5, 7, 9]
- y = [2, 6, 10, 14, 18]

**Analytical Formulas**:
```
θ₁ = (n·Σxy - Σx·Σy) / (n·Σx² - (Σx)²)
θ₀ = ȳ - θ₁·x̄
```

**Results**:
- θ₀ (intercept) = 0.0
- θ₁ (slope) = 2.0
- Model: y = 2x (perfect linear fit)

### Question 2: Multivariate Linear Regression (15 points)

**Objective**: Implement a custom multivariate regression function using matrix operations.

**Dataset**: 150 samples with 2 features from `reg_dataset.json`

**Analytical Solution**:
```
θ = (XᵀX)⁻¹Xᵀy
```

**Implementation**:
- Custom `multivariate_regression()` function
- Training on 149 samples
- Testing on 1 held-out sample

**Results**:
- θ₀ = 0.0
- θ₁ = 1.0
- θ₂ = 1.0
- Model: y ≈ x₁ + x₂
- Prediction Error: 0.00% (perfect fit)

## Part II: Clustering

### Question 1: Manual K-means Algorithm (40 points)

**Objective**: Perform k-means clustering manually to understand the algorithm's mechanics.

**Dataset**: S = {2, 3, 4, 10, 11, 12, 20, 25, 30}

**Initial Centroids**: c₁ = 6, c₂ = 15

**Algorithm Steps**:
1. **Assignment**: Assign each point to the nearest centroid
2. **Update**: Recalculate centroids as the mean of assigned points
3. **Repeat**: Until centroids no longer change (convergence)

**Results**:

| Iteration | Cluster 1 | Cluster 2 | Centroid 1 | Centroid 2 |
|-----------|-----------|-----------|------------|------------|
| 0 (Initial) | - | - | 6.00 | 15.00 |
| 1 | {2,3,4,10} | {11,12,20,25,30} | 4.75 | 19.60 |
| 2 | {2,3,4,10,11,12} | {20,25,30} | 7.00 | 25.00 |
| 3 | {2,3,4,10,11,12} | {20,25,30} | 7.00 | 25.00 |

**Convergence**: Achieved after 3 iterations

### Question 2: K-means on Iris Dataset (15 points)

**Objective**: Apply k-means clustering using scikit-learn on a real-world dataset.

**Dataset**: Iris flower dataset (150 samples, 4 features)
- Features: sepal length, sepal width, petal length, petal width
- Classes: 3 types of iris flowers

**Implementation**:
- Train on 149 samples
- Test on 1 held-out sample
- 3 clusters (k=3)

**Results**:
- **Test Prediction**: CORRECT (predicted cluster 2, actual cluster 2)
- **Training Accuracy**: 89.26% (with optimal label mapping)
- **Cluster Distribution**:
  - Cluster 0: 39 samples
  - Cluster 1: 50 samples
  - Cluster 2: 60 samples

**Confusion Matrix**:
```
[[ 0 50  0]
 [ 3  0 47]
 [36  0 13]]
```

## Results

### Summary Table

| Question | Type | Accuracy/Error | Status |
|----------|------|----------------|--------|
| Part I - Q1 | Univariate Regression | Perfect fit (0% error) | ✅ PASS |
| Part I - Q2 | Multivariate Regression | 0.00% error | ✅ PASS |
| Part II - Q1 | Manual K-means | Converged in 3 iterations | ✅ PASS |
| Part II - Q2 | Iris K-means | 89.26% accuracy | ✅ PASS |

## Key Learnings

### Regression Insights
1. **Analytical solutions** provide exact parameters without iterative optimization
2. **Matrix formulation** (XᵀX)⁻¹Xᵀy efficiently handles multivariate cases
3. Perfect fits occur when data follows the assumed linear relationship exactly

### Clustering Insights
1. **K-means convergence** depends on initial centroid placement
2. **Label permutation problem**: Cluster labels (0,1,2) don't inherently map to true classes
3. **Optimal label mapping** (Hungarian algorithm) needed for accurate evaluation
4. Real-world clustering often requires domain knowledge to interpret results

### Implementation Notes
- Used **NumPy** for efficient array operations
- Applied **scikit-learn** for production-ready k-means implementation
- Demonstrated both **theoretical understanding** (manual calculations) and **practical skills** (library usage)

## Code Structure

### Functions

**`multivariate_regression(X, y)`**
- Computes regression parameters using analytical solution
- Returns: θ vector (including intercept)

**`predict(X, theta)`**
- Makes predictions using computed parameters
- Returns: predicted y values

**`kmeans_iteration(S, c1, c2)`**
- Performs one iteration of k-means algorithm
- Returns: clusters and updated centroids

## Dataset Information

### Regression Dataset (`reg_dataset.json`)
- **Samples**: 150
- **Features**: 2 (X₁, X₂)
- **Target**: Continuous values
- **Relationship**: y ≈ x₁ + x₂

### Iris Dataset (`iris_dataset.json`)
- **Samples**: 150
- **Features**: 4 (sepal length/width, petal length/width)
- **Classes**: 3 (Setosa, Versicolor, Virginica)
- **Source**: Classic Fisher's Iris dataset

## References

- **Linear Regression**: Analytical solution using normal equation
- **K-means Algorithm**: Lloyd's algorithm (1957)
- **Iris Dataset**: R.A. Fisher (1936)
- **Hungarian Algorithm**: For optimal label assignment in clustering evaluation

## Author

Andrew Baez

## License

Academic assignment - For educational purposes only
