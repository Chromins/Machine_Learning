x = int(input())
y = int(input())
eta = float(input())
epochs = 50
f = round(x ** 2 + y ** 2, 3)
print(f'0 итерация: ({x:.3f}, {y:.3f}), f(M) = {f:.3f}')

for i in range(1, epochs + 1):
    grad = tuple(2 * coord for coord in (x, y))
    x, y = tuple(
        coord - eta * g
        for coord, g in zip((x, y), grad)
    )
    f = x ** 2 + y ** 2
    print(f'{i} итерация: ({x:.3f}, {y:.3f}), f(M) = {f:.3f}')