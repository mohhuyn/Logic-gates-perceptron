# Perceptron from scratch

Rosenblatt's perceptron written with NumPy only, and trained to separate two species of iris flowers: **setosa** and **versicolor**.

I wrote this project to understand how a single artificial neuron learns, before moving on to neural networks.

![Data, mistakes per epoch and decision regions](results.png)

## How it works

For each flower `x` with true label `y` (-1 or 1):

```
z      = w . x + b              score
y_hat  = 1 if z >= 0 else -1    prediction
update = eta * (y - y_hat)      0 when the prediction is correct
w      = w + update * x
b      = b + update
```

The weights change only when the perceptron makes a mistake.

## Results

The model uses two features, sepal length and petal length, on 100 flowers.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 to 10 |
|---|---|---|---|---|---|---|
| Mistakes | 2 | 2 | 3 | 2 | 1 | 0 |

Training accuracy: **100 %**. This is measured on the training data, not on new flowers.

## Logic gates

`logic_gates.py` trains the same kind of perceptron on logic gates, with labels 0 and 1.

![Separation found for each gate](logic_gates.png)

| Gate | One perceptron is enough? |
|---|---|
| NOT, OR, AND, NOR, NAND | yes |
| XOR, XNOR | no, no straight line separates the answers |

XOR and XNOR work with two layers of perceptrons:

```
XOR  = AND(OR, NAND)
XNOR = OR(AND, NOR)
```

## Run it

```bash
pip install numpy pandas matplotlib
python perceptron_iris.py
python logic_gates.py
```

The iris dataset is downloaded from the UCI repository, so you need an internet connection.

## Limits

- It is a linear model: with two features, it can only draw a straight line.
- It never settles if the classes overlap, as versicolor and virginica do.
- One perceptron alone cannot learn XOR.

## References

- Sebastian Raschka, *Python Machine Learning*, Packt Publishing, 2015, chapter 2. The code follows the approach of this chapter.
- [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris), UCI Machine Learning Repository.

## Author

belbekri.mb
