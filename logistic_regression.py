import torch 
from sklearn import datasets 
import numpy as np
import matplotlib as plt 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch.nn as nn 

# load data 
dataset = datasets.load_breast_cancer()
X,Y = dataset.data , dataset.target
n_samples ,n_features = X.shape 

# split data 
X_train , X_test , Y_train ,Y_test = train_test_split(X,Y,test_size=0.2,random_state=1234)

# data scaling 
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# tranform data from numpy array into torch tensor 
X_train = torch.from_numpy(X_train.astype(np.float32))
X_test = torch.from_numpy(X_test.astype(np.float32))
Y_train = torch.from_numpy(Y_train.astype(np.float32))
Y_test = torch.from_numpy(Y_test.astype(np.float32))

#reshape the target 
Y_train = Y_train.view(Y_train.shape[0],1)
Y_test = Y_test.view(Y_test.shape[0],1)

# model creation 
class Model(nn.Module) : 
    def __init__(self,n_input_features):
        super(Model,self).__init__()
        self.linear = nn.Linear(n_input_features,1)


    def forward(self,X) : 
        Y_predicted = torch.sigmoid(self.linear(X))
        return Y_predicted
    
model = Model(n_features)

# loss and optimizer  
num_epochs = 70
learning_rate = 0.01
criterion = nn.BCELoss()
optimize = torch.optim.SGD(model.parameters(),lr=learning_rate)

# training loop 
for epoch in range (num_epochs) : 
    y_predicted = model(X_train)
    loss = criterion(y_predicted,Y_train)
    loss.backward()
    optimize.step()
    optimize.zero_grad()
    if (epoch+1) % 10 == 0:
        print(f'epoch: {epoch+1}, loss = {loss.item():.4f}')

with torch.no_grad():
    y_predicted = model(X_test)
    y_predicted_cls = y_predicted.round()
    acc = y_predicted_cls.eq(Y_test).sum() / float(Y_test.shape[0])
    print(f'accuracy: {acc.item():.4f}')


