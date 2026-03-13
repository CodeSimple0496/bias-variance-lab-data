# Bias-Variance Lab: Crop Productivity Index (CPI) Analysis

## Overview
This repository contains the codebase and analytical research for the **Bias-Variance Lab (Real Data Version)** project. 

The primary objective of this project is to evaluate machine learning model performances, explore the bias-variance tradeoff, and refine feature engineering techniques for forecasting the **Crop Productivity Index (CPI)** using real-world agricultural datasets.

## Project Scope & Accomplishments
Throughout this project, the following milestones have been achieved:

- **Advanced Feature Engineering**: 
  - Calculated the `Total Cultivated Area` dynamically by safely excluding aggregated columns.
  - Engineered critical regional agricultural indicators such as the `Diversification Index`, `Commercial Ratio`, and `Horticulture Ratio`, with mathematical stability (e.g., preventing division by zero).
- **Exploratory Data Analysis & Statistical Validation**: 
  - Visualized and analyzed the correlations between our engineered metrics and the target variable (CPI).
  - Categorized crop analysis into distinct areas including Cereals, Commercial crops, Fodder, Horticulture, Oilseeds, and Pulses.
- **Time-Aware Data Splitting**: 
  - To simulate authentic real-world forecasting, implemented a time-aware train-test evaluation strategy. Data was logically split into a training set (pre-2016) and a testing set (2016 onwards).
- **Rigorous Bias-Variance Analysis**: 
  - Trained, tuned, and cross-examined a suite of models including **Linear Regression, Ridge, Lasso, and Decision Trees**. 
  - Conducted robust comparative analysis to understand how model complexity affects the tradeoff between training bias and testing variance.

## Core Dataset
- **ICRISAT District-Level Data**: Comprehensive agricultural timeline datasets containing diverse features essential for localized crop yield predictions. (`ICRISAT-District_Level_Data_Cleaned.csv`, `ICRISAT_Final_Modeling_Dataset.csv`)

## Repository Structure
- `Crop_Categories_EDA/`: Modular Exploratory Data Analysis notebooks divided by crop grouping.
- `Crop_Categories_CPI/`: Individualized modeling and standardizing scripts for computing crop specific CPI.
- `Bias_Variance_Lab.ipynb` & `Elite_Econometrics_Lab.ipynb`: Main experimentation notebooks covering the statistical procedures and regression results. 

## Future Work
- Extend modeling algorithms and introduce hyperparameter grid search.
- Develop predictive dashboards for agricultural outputs.
