# End-to-End Machine Learning Project (MLOps)

A production-ready machine learning pipeline for predicting housing prices using ZenML, MLflow, and scikit-learn. This project implements best practices for model training, experiment tracking, and deployment.

## 🎯 Project Overview

**Prices Predictor System** — An end-to-end ML system that:
- Trains a regression model to predict housing prices
- Tracks experiments and model metrics using MLflow
- Orchestrates pipelines using ZenML
- Follows MLOps best practices with version control and reproducibility
- Supports model deployment and batch predictions

**Dataset:** Ames Housing Dataset (housing prices and property features)

## 📊 Key Features

- **ML Pipeline Orchestration** — Built with ZenML for reproducible, scalable pipelines
- **Experiment Tracking** — MLflow integration for experiment comparison and model registry
- **Data Analysis** — Comprehensive EDA with univariate, bivariate, and multivariate analysis
- **Preprocessing** — Handling missing values, categorical encoding, feature scaling
- **Model Training** — Scikit-learn-based regression models
- **Batch Prediction** — Sample prediction script for inference
- **Model Deployment** — Docker support for containerized deployment

## 🏗️ Project Structure

```
prices-predictor-system/
├── config.yaml                      # ZenML & model configuration
├── requirements.txt                 # Python dependencies
├── run_pipeline.py                  # Main entry point for training
├── run_deployment.py                # Deployment orchestration
├── sample_predict.py                # Batch prediction script
├── pipelines/
│   ├── training_pipeline.py         # Training pipeline definition
│   └── deployment_pipeline.py       # Deployment pipeline
├── steps/
│   ├── data_loading.py              # Data loading steps
│   ├── preprocessing.py             # Data preprocessing
│   ├── model_training.py            # Model training logic
│   ├── evaluation.py                # Model evaluation
│   └── predictions.py               # Prediction steps
├── analysis/
│   ├── basic_data_inspection.py     # Data overview & statistics
│   ├── univariate_analysis.py       # Single feature distributions
│   ├── bivariate_analysis.py        # Feature relationships
│   ├── multivariate_analysis.py     # Multi-feature analysis
│   └── missing_values_analysis.py   # Missing data patterns
├── EDA.ipynb                        # Jupyter notebook for exploratory analysis
└── artifacts/                       # Generated models, scalers, encoders
    ├── model.pkl                    # Trained model
    ├── preprocessor.pkl             # Feature preprocessor
    └── mlruns/                      # MLflow experiment tracking
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/UsmanMatheen/End-to-End-Machine-Learning-Project-MLops.git
   cd End-to-End-Machine-Learning-Project-MLops/prices-predictor-system
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Pipeline

**Train the model:**
```bash
python run_pipeline.py
```

This will:
- Load and preprocess the Ames Housing dataset
- Train a regression model
- Log metrics and artifacts to MLflow
- Display the MLflow UI command for experiment inspection

**View MLflow UI:**
After training, run the suggested command:
```bash
mlflow ui --backend-store-uri 'file:///path/to/mlruns'
```
Then open http://localhost:5000 in your browser to explore experiment runs.

**Make predictions:**
```bash
python sample_predict.py
```

**Deploy the model:**
```bash
python run_deployment.py
```

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| zenml | 0.64.0 | Pipeline orchestration |
| mlflow | 2.15.1 | Experiment tracking & model registry |
| scikit-learn | 1.3.2 | ML algorithms & preprocessing |
| pandas | 2.0.3 | Data manipulation |
| numpy | 1.24.4 | Numerical computing |
| matplotlib | 3.7.5 | Data visualization |
| seaborn | 0.13.2 | Statistical visualization |
| statsmodels | 0.14.1 | Statistical modeling |
| click | 8.1.3 | CLI framework |

## 🔍 Data Analysis

The project includes comprehensive exploratory data analysis:

- **Basic Inspection** (`basic_data_inspection.py`) — Dataset shape, types, duplicates, summary stats
- **Univariate Analysis** (`univariate_analysis.py`) — Distribution of individual features
- **Bivariate Analysis** (`bivariate_analysis.py`) — Relationships between pairs of variables
- **Multivariate Analysis** (`multivariate_analysis.py`) — Complex multi-feature patterns
- **Missing Values** (`missing_values_analysis.py`) — Handling missing data strategies
- **Interactive Notebook** (`EDA.ipynb`) — Full exploratory analysis in Jupyter

## 🤖 Model Training

The training pipeline:

1. **Data Loading** — Load Ames Housing dataset
2. **Exploratory Analysis** — Generate data insights
3. **Preprocessing** — Handle missing values, encode categoricals, scale features
4. **Model Training** — Train regression model (scikit-learn)
5. **Evaluation** — Calculate MAE, RMSE, R² metrics
6. **Artifact Storage** — Save model, preprocessor, and metadata

**Metrics Tracked:**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Squared Error (MSE)

## 📈 MLflow Integration

Experiment tracking with MLflow:
- **Parameters** — Model hyperparameters
- **Metrics** — Performance scores (MAE, RMSE, R²)
- **Artifacts** — Trained models, preprocessors, data profiles
- **Model Registry** — Version and stage models for production

View experiments:
```bash
mlflow ui
```

## 🐳 Docker Deployment

Deploy the model using Docker:
```bash
python run_deployment.py
```

Configuration in `config.yaml`:
```yaml
settings:
  docker:
    required_integrations:
      - mlflow
```

## 🔧 Design Patterns Used

- **Factory Design Pattern** (`factory_design_pattern.py`) — Component creation
- **Strategy Design Pattern** (`strategy_design_pattern.py`) — Algorithm switching
- **Template Design Pattern** (`template_design_pattern.py`) — Pipeline template

## 📋 Sample Prediction

Run batch predictions on new data:
```bash
python sample_predict.py
```

Example usage:
```python
import pickle

# Load trained model
with open('artifacts/model.pkl', 'rb') as f:
    model = pickle.load(f)

# Make predictions
predictions = model.predict(X_test)
```

## 🛠️ Configuration

Edit `config.yaml` to customize:
- Model name and description
- Tags and licensing
- Docker and MLflow settings
- Cache behavior

Example:
```yaml
enable_cache: False

settings:
  docker:
    required_integrations:
      - mlflow

model:
  name: prices_predictor
  license: Apache 2.0
  description: Predictor of housing prices.
  tags: ["regression", "housing", "price_prediction"]
```

## 📊 Results & Metrics

After running the pipeline, view detailed metrics and visualizations:
- Training performance plots
- Feature importance (if using tree-based models)
- Residual analysis
- Experiment comparisons in MLflow UI

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -m 'Add feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Submit a pull request

## 📝 License

This project is licensed under the **Apache 2.0 License** — see the LICENSE file for details.

## 👨‍💼 Author

**Usman Matheen**  
GitHub: [@UsmanMatheen](https://github.com/UsmanMatheen)

## 📚 Resources

- [ZenML Documentation](https://docs.zenml.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Ames Housing Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- [Scikit-learn Regression](https://scikit-learn.org/stable/modules/regression.html)

## 🐛 Troubleshooting

**MLflow UI not starting?**
- Ensure MLflow is installed: `pip install mlflow`
- Check the backend store path in the error message
- Try: `mlflow ui --host 0.0.0.0 --port 5000`

**Import errors?**
- Reinstall dependencies: `pip install --upgrade -r requirements.txt`
- Verify Python version: `python --version` (requires 3.8+)

**Model pickle errors?**
- Ensure artifacts folder exists: `mkdir -p artifacts`
- Verify scikit-learn version compatibility between training and prediction

## 🗺️ Roadmap

- [ ] Add hyperparameter tuning (GridSearchCV)
- [ ] Implement cross-validation
- [ ] Add feature engineering pipeline
- [ ] Support multiple model architectures
- [ ] Add API endpoint for predictions (FastAPI)
- [ ] Implement model monitoring and drift detection
- [ ] Add unit and integration tests

---

**Last Updated:** November 2025  
**Status:** Active Development
