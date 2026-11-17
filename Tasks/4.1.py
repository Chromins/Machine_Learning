# 12)	Описать функцию Calc, выполняющую над ненулевыми вещественными числами A и B одну из арифметических операций и возвращающую её результат. Вид операции определяется целым параметром Op: 1 — вычитание, 2 — умножение, 3 — деление, остальные значения — сложение.

'''
Operator = input('Введите оператор(Op: 1 — вычитание, 2 — умножение, 3 — деление, остальные значения — сложение): ')
'''

def calc(A, B, operator):
    if operator == 1:
        return A - B
    elif operator == 2:
        return A * B
    elif operator == 3:
        if B != 0:
            return A / B
        else:
            raise ValueError('На ноль делить нельзя!')
    else:
        if isinstance(operator, int) and operator > 3:
            return A + B
        else:
            raise ValueError('Некорректная запись оператора!')

result = calc(0.5, 0, 30)
print(f'Результат: {result:.2f}')