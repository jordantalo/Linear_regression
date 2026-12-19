import json
import math

def load_params(filename: str) -> tuple[float, float]:

    with open(filename, 'r') as f:
        d = json.load(f)

    if not d:
        raise ValueError("No data found from training model")

    t0 = d.get('theta_0')
    t1 = d.get('theta_1')

    if (t0 is None or t1 is None):
        raise ValueError("No data found from training model")

    valid_num = (int, float)
    if not isinstance(t0, valid_num) or not isinstance(t1, valid_num):
        raise ValueError("Not valid data extracted from json")

    t0_f, t1_f = float(t0), float(t1)
    if not (math.isfinite(t0_f) and math.isfinite(t1_f)):
        raise ValueError("Non-finite parameters in json")

    return (t0, t1)

def predict(mileage: float, t0: float, t1: float):
    price = t0 + mileage * t1
    return price

def get_stdin() -> str:
    mileage: str = input("Entrez le kilometrage de votre voiture, nous tenterons d'estimer son prix: ")
    return mileage

def get_user_input() -> float:

    while True:
        raw = get_stdin().strip().replace(",", ".")
        try:
            value = float(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        print("Vous devez entrer un nombre positif")

def display_result(price: float):
    print(f"L'estimation du prix de votre voiture est: {price:.2f} €")

def main():
    t0: float = 0
    t1: float = 0
    
    try:    
        t0, t1 = load_params('thetas.json')
        mileage: float = get_user_input()
        price = predict(mileage, t0, t1)
        display_result(price)
    
    except Exception as e:
        print("Erreur: ", e)

if __name__ == '__main__':
    main()    
