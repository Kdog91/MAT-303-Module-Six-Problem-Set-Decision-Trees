# MAT 303 Module Six Problem Set: Decision Trees

## Project Overview

This repository contains the work for the Module Six Problem Set for MAT 303 (Applied Statistics for STEM). This project introduces **decision tree models**, a powerful and interpretable machine learning technique used for both classification and regression problems.

The analysis covers two distinct scenarios:

1.  **Classification Decision Tree**: Using credit card customer data to predict whether a customer will **default** on their credit based on their payment history, credit utilization, and assets.

2.  **Regression Decision Tree**: Using economic data to predict **wage growth** based on unemployment, GDP growth, and recession status.

Decision trees are particularly valuable because they produce simple, rule-based structures that are easy to interpret and communicate to non-technical stakeholders.

## Repository Contents

This repository includes the following files:

- **`MAT303_Module_Six_Problem_Set_Report (1) (1).docx`**: The final written report in Word format. This document contains the full analysis for both decision tree models, including introduction, methodology, results, and practical conclusions.
- **`Module Six Problem Set V2 (1).html`**: An HTML export of the Jupyter Notebook containing all R code used in the analysis. This file serves as the technical appendix, showing data preparation, tree construction, pruning, evaluation, and predictions.
- **`MAT 303 Module Six Problem Set Guidelines and.txt`**: The original assignment instructions and grading rubric provided by the course.

## Key Analysis Performed

### Part 1: Classification Decision Tree (Credit Default Prediction)

- **Response Variable**: `default` (no/yes)
- **Predictors**: `missed_payment` (no/yes), `credit_utilize` (decimal), `assets` (none, car only, house only, car and house)
- **Data Split**: 70% training, 30% validation
- **Purpose**: To predict whether a customer will default based on their financial behavior and asset ownership.

### Part 2: Regression Decision Tree (Wage Growth Prediction)

- **Response Variable**: `wage_growth` (continuous)
- **Predictors**: `economy` (no_recession/recession), `unemployment` (rate), `gdp` (growth rate)
- **Data Split**: 80% training, 20% validation
- **Purpose**: To predict wage growth based on economic conditions.

### Key Steps Performed:

1.  **Data Preparation**: Loading datasets and ensuring variables are correctly typed.
2.  **Train/Validation Split**: Partitioning data using `set.seed()` for reproducibility.
3.  **Tree Construction**: Using the `rpart()` function with `method = "class"` (classification) or `"anova"` (regression).
4.  **Cost-Complexity Pruning**:
    - Examining the `printcp()` table to understand tree complexity and cross-validation error.
    - Plotting cross-validation error vs. cost-complexity parameter (`cp`) using `plotcp()`.
    - Selecting an optimal `cp` value using the **1-SE rule** (largest `cp` with error within 1 standard error of the minimum).
5.  **Tree Visualization**: Plotting the pruned tree using `rpart.plot()`.
6.  **Model Evaluation**:
    - **Classification Tree**: Calculating Accuracy, Precision, and Recall from the confusion matrix.
    - **Regression Tree**: Calculating Root Mean Squared Error (RMSE) on the validation set.
7.  **Making Predictions**: Using the models to predict outcomes for new observations.

## How to Use This Repository

1.  **For Reviewers/Instructors**: The primary documents for review are the **Problem Set Report (DOCX)** and the **Jupyter Notebook (HTML)**. The report provides the narrative and interpretation, while the HTML file provides the underlying code and raw outputs.

2.  **For Students**: This repository serves as a practical example of building and evaluating decision trees in R. To replicate the analysis:
    - Open the `Module Six Problem Set V2 (1).html` file in any web browser to view the code and its outputs.
    - The `credit_card_default.csv` and `economic.csv` datasets are required to run the code. You may need to obtain these files from your course materials.

### Key Code Blocks from the Notebook

The notebook shows the R code for building and evaluating both decision trees:

#### Classification Tree
```r
# ----- Split into training/validation (70/30) -----
set.seed(6751342)
samp.size <- floor(0.70 * nrow(credit_default))
train_ind <- sample(seq_len(nrow(credit_default)), size = samp.size)
train.data1 <- credit_default[train_ind,]
test.data1 <- credit_default[-train_ind,]

# ----- Build initial classification tree -----
set.seed(6751342)
model1 <- rpart(default ~ missed_payment + credit_utilize + assets, 
                method="class", data=train.data1, 
                control = rpart.control(minsplit=10))
printcp(model1)

# ----- Plot cross-validation error vs cp -----
plotcp(model1, minline=TRUE, lty=3, col=2)

# ----- Prune the tree using cp = 0.03 -----
set.seed(6751342)
pruned_model1 <- rpart(default ~ missed_payment + credit_utilize + assets, 
                       method="class", data=train.data1, 
                       control = rpart.control(cp = 0.03))
rpart.plot(pruned_model1)

# ----- Confusion matrix -----
pred1 <- predict(pruned_model1, newdata=test.data1, type='class')
conf.matrix1 <- table(test.data1$default, pred1)
# ----- Build initial regression tree -----
set.seed(6751342)
model2 <- rpart(wage_growth ~ economy + unemployment + gdp, 
                method="anova", data=train.data2, 
                control = rpart.control(minsplit=10))
printcp(model2)

# ----- Prune the tree using cp = 0.014 -----
set.seed(6751342)
pruned_model2 <- rpart(wage_growth ~ economy + unemployment + gdp, 
                       method="anova", data=train.data2, 
                       control = rpart.control(cp = 0.014))
rpart.plot(pruned_model2)

# ----- RMSE -----
pred2 <- predict(pruned_model2, newdata=test.data2, type='vector')
rmse <- sqrt(sum((pred2 - test.data2$wage_growth)^2) / length(pred2))
Key Findings
Classification Tree (Credit Default)
Pruned Tree: Uses credit_utilize and assets as splitting variables. missed_payment was not used in the pruned tree.

Key Rule: Customers with credit utilization below 0.269 are predicted not to default. For customers with higher utilization, asset ownership becomes a differentiating factor.

Validation Performance:

Accuracy: 95.56%

Precision: 95.00%

Recall: 96.94%

Practical Insight: Credit utilization is the dominant predictor of default risk, with asset ownership providing additional discrimination for customers in the middle utilization range.

Regression Tree (Wage Growth)
Pruned Tree: Uses unemployment and gdp as splitting variables. economy (recession status) was not used in the tree.

Key Rule: Unemployment is the dominant predictor. Observations with unemployment ≥ 3.69% are predicted to have lower wage growth (2.62–5.69), while those with unemployment < 3.69% have higher predicted wage growth (7.69–10.28).

Validation Performance: RMSE = 0.849 (predictions are within about 0.85 percentage points of actual values).

Practical Insight: Unemployment and GDP growth capture the relevant economic signal more directly than a binary recession indicator.

Model Comparison
Metric	Classification Tree	Regression Tree
Model Type	Classification	Regression
Response	default (no/yes)	wage_growth (continuous)
Key Predictors	credit_utilize, assets	unemployment, gdp
Validation Performance	95.56% Accuracy	0.849 RMSE
Splits in Pruned Tree	3	4
Practical Implications
For Credit Card Company
The classification tree provides a clear, interpretable decision rule for flagging customers at high risk of default.

The model can inform decisions about credit limits, account monitoring, and proactive outreach to at-risk customers.

The simple rule-based structure makes it easy to explain to non-technical stakeholders.

For Government/Economic Analysts
The regression tree provides a straightforward way to estimate wage growth under different unemployment and GDP scenarios.

The model can support economic forecasting and policy planning.

The finding that recession status does not contribute to the tree suggests that unemployment and GDP growth are more direct predictors of wage growth.

Technologies Used
Language: R

Key Packages: rpart (decision trees), rpart.plot (tree visualization)

Key Functions: rpart(), printcp(), plotcp(), rpart.plot(), predict()

Author
Kevin Simmons
