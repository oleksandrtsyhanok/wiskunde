# hier zit de manuel berekene gradient om die voor de plots uit te halen
# mijn versie
# gebruik deze voor ed plots


import torch, numpy as np, pandas as pd
from torch import tensor
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from sklearn.model_selection import train_test_split

df = pd.read_csv('train.csv')

# Clean
modes = df.mode().iloc[0]
df.fillna(modes, inplace=True)
df['LogFare'] = np.log(df['Fare'] + 1)

df = pd.get_dummies(df, columns=['Sex', 'Pclass', 'Embarked'], dtype=int)

t_dependent = tensor(df['Survived'])
indep_colmns = ['Age', 'SibSp', 'Parch', 'LogFare', 'Sex_male', 'Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
t_independent = tensor(df[indep_colmns].values, dtype=torch.float)
vals, indices = t_independent.max(dim=0)
t_independent = t_independent / vals

print(t_independent.shape)
print(t_dependent.shape)

torch.manual_seed(442)

# Model
corr_matrx = df[indep_colmns].corr()
# sns.heatmap(corr_matrx, annot=True)
v_colmns = ['LogFare']
v_indep = tensor(df[v_colmns].values, dtype=torch.float)
vals, indices = v_indep.max(dim=0)
v_indep = v_indep / vals


n_coeff = t_independent.shape[1]
coeffs = torch.rand(n_coeff)-0.5
print(t_independent.shape, coeffs.shape)

def calc_preds(coeffs, indeps):
    return torch.sigmoid((indeps*coeffs).sum(axis=1))

test_pred = calc_preds(coeffs, t_independent)
print(test_pred.shape)

# Loss
def calc_loss(coeffs, indeps, depends):
    """(Predicted - Labels), dan zoekt mean voor elke output en zet die in de positieve getal"""
    return torch.abs(calc_preds(coeffs, indeps) - depends).mean()

test_loss = calc_loss(coeffs, t_independent, t_dependent)
print(test_loss)

# Gradient
def calc_grad(coeffs, indeps, depends):
    preds = calc_preds(coeffs, indeps)
    error = torch.sign(preds - depends) * (preds * (1 - preds))
    error = error.unsqueeze(1)
    return (error * indeps).mean(axis=0)

grad = calc_grad(coeffs, t_independent, t_dependent)

print(grad)

# Update weights
def upd_coeffs(coeffs, grad, lr):
    return coeffs - grad * lr

# Training

# split
trn_indep, val_indep, trn_dep, val_dep = train_test_split(
    t_independent, t_dependent, test_size=0.2, random_state=42
)
print(len(trn_indep), len(val_indep))


def one_epoch(coeffs, lr):
    loss = calc_loss(coeffs, trn_indep, trn_dep)

    grad = calc_grad(coeffs, trn_indep, trn_dep)

    coeffs = upd_coeffs(coeffs, grad, lr)

    print(f'Current loss: {loss}')
    return coeffs, grad, loss


def train_loop(epoch=80, lr=2):
    torch.manual_seed(442)
    n_coeff = t_independent.shape[1]
    coeffs = torch.rand(n_coeff)-0.5

    coeffs_hist = []
    grad_hist = []
    loss_hist = []

    for i in range(epoch):
        coeffs, grad, loss = one_epoch(coeffs, lr)
        coeffs_hist.append(coeffs)
        loss_hist.append(loss)
        grad_hist.append(grad)
    return coeffs, coeffs_hist, grad_hist, loss_hist

coeffs, coeffs_hist, grad_hist, loss_hist = train_loop()
print(coeffs)

# make grad_history in training loop
# что если я отслежу вес и лос только для одного варибла и это визуализирую
# 1 и 2д графы с уже посчитанной моделью где отслеживаю изминения веса для конретной вариаблы и плотаю это на график или плоскость

print(coeffs_hist)
fare_coeff_hist = [col[3] for col in coeffs_hist]
age_coeff_hist = [col[0] for col in coeffs_hist]

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={'projection': '3d'})
ax.plot(fare_coeff_hist, age_coeff_hist, loss_hist, c='green')
plt.show()