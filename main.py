# eigenlijk overgeschrijvende van de notebook


import torch, numpy as np, pandas as pd
from torch import tensor
from fastai.data.transforms import RandomSplitter

np.set_printoptions(linewidth=140)
torch.set_printoptions(linewidth=140, sci_mode=False, edgeitems=7)
pd.set_option('display.width', 140)
df = pd.read_csv('train.csv')
print(df.dtypes)
print(df.isna().sum())
print(df.describe(include=[object]))

# Cleaning
modes = df.mode().iloc[0]
df.fillna(modes, inplace=True)
print(df.isna().sum())
df['LogFare'] = np.log(df['Fare'] + 1)

df = pd.get_dummies(df, columns=['Sex', 'Pclass', 'Embarked'], dtype=int)
print(df.columns)

t_dependent = tensor(df['Survived'])
indep_colmns = ['Age', 'SibSp', 'Parch', 'LogFare', 'Sex_male', 'Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
print(df[indep_colmns].head())
t_independent = tensor(df[indep_colmns].values, dtype=torch.float)
vals, indices = t_independent.max(dim=0)
t_independent = t_independent / vals
# print(vals, indices)

torch.manual_seed(442)

# Lineir Model

n_coeff = t_independent.shape[1]
print(t_independent.shape)
coeffs = torch.rand(n_coeff)-0.5
# print(coeffs)
# print((t_independent * coeffs)[:5])
def calc_preds(coeffs, indeps):
    return (indeps * coeffs).sum(axis=1)


# Loss
def calc_loss(coeffs, indeps, depends):
    return torch.abs(calc_preds(coeffs, indeps) - depends).mean()

# Gradient descent step

# Calculate gradient (later met de hand)
coeffs.requires_grad_()

# Track loss
loss = calc_loss(coeffs, t_independent, t_dependent)
print(loss)

# Calculate gradients
loss.backward()
with torch.no_grad():
    coeffs.sub_(coeffs.grad * 0.1)
    coeffs.grad.zero_()
    print(calc_loss(coeffs, t_independent, t_dependent))

# Training
trn_split,val_split=RandomSplitter(seed=42)(df)
trn_indep,val_indep = t_independent[trn_split],t_independent[val_split]
trn_dep,val_dep = t_dependent[trn_split],t_dependent[val_split]
print(len(trn_indep),len(val_indep))

def update_coeffs(coeffs, lr):
    coeffs.sub_(coeffs.grad * lr)
    coeffs.grad.zero_()

def one_epoch(coeffs, lr):
    loss = calc_loss(coeffs, trn_indep, trn_dep)
    loss.backward()
    with torch.no_grad(): update_coeffs(coeffs, lr)
    print(f"{loss:.3f}", end="; ")

def init_coeffs(): return (torch.rand(n_coeff)-0.5).requires_grad_()

def train_model(epochs=30, lr=0.01):
    torch.manual_seed(442)
    coeffs = init_coeffs()
    for i in range(epochs): one_epoch(coeffs, lr=lr)
    return coeffs

coeffs = train_model(18, lr=0.2)
print(coeffs)

print("")

def show_coeffs(): return dict(zip(indep_colmns, coeffs.requires_grad_(False)))
print(show_coeffs())

preds = calc_preds(coeffs, val_indep)

results = val_dep.bool()==(preds>0.5)

print(results.float().mean())

def calc_preds(coeffs, indeps): return torch.sigmoid((indeps*coeffs).sum(axis=1))
coeffs = train_model(lr=100)

preds = calc_preds(coeffs, val_indep)

results = val_dep.bool()==(preds>0.5)

print(results.float().mean())