# Linear Regression with PyTorch

This is a simple implementation of **linear regression** using **PyTorch**. The code generates synthetic data, trains a linear model, and visualizes both the predictions and the training loss.

---

## **Project Overview**

- **Data**: Synthetic data created using `sklearn.datasets.make_regression`  
- **Model**: Single-layer linear regression (`nn.Linear`)  
- **Loss Function**: Mean Squared Error (`nn.MSELoss`)  
- **Optimizer**: Stochastic Gradient Descent (`torch.optim.SGD`)  
- **Training**: 100 epochs, learning rate 0.01  
- **Visualization**:  
  - Original data vs model predictions  
  - Training loss over epochs  


## **Dependencies**

- Python 3.11
- PyTorch
- NumPy
- Scikit-learn
- Matplotlib
