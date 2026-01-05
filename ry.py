import torch 
from sklearn import datasets
import torch.nn as nn
import numpy as np 
import matplotlib.pyplot as plt

# data preparation 

X_np ,Y_np = datasets.make_regression(
    n_samples=200,
    n_features=1,
    noise=20, 
    random_state=8)

X = torch.from_numpy(X_np.astype(np.float32))
Y = torch.from_numpy(Y_np.astype(np.float32))
Y = Y.view(Y.shape[0],1)
n_samples, n_features = X.shape

# model creation 

input_size = n_features 
output_size = 1
model  = nn.Linear(input_size,output_size)

criterion= nn.MSELoss() 

learning_rate = 0.01
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate)

losses = []

# training 
num_epochs = 100
for epoch in range (num_epochs):
  Y_predicted = model(X)
  loss = criterion(Y_predicted,Y)
  loss.backward()
  optimizer.step()
  optimizer.zero_grad()
  if (epoch+1) % 10 == 0:
        print(f'epoch: {epoch+1}, loss = {loss.item():.4f}')
  losses.append(loss.item())      
# plot prediction and dataset
prediction = model(X).detach().numpy()
plt.plot(X_np,Y_np,'ro')
plt.plot(X_np,prediction,'b')
plt.show()
# plot loss 
plt.figure(figsize=(8,5))
plt.plot(range(1, num_epochs+1), losses, color='green', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training Loss Curve')
plt.grid(True)
plt.show() 


















