import argparse

from pricing import load_model, predict_price


def main():
    parser = argparse.ArgumentParser(description="Print an estimated used car price in USD.")
    parser.add_argument("--brand", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--year", required=True)
    parser.add_argument("--mileage", required=True, help="Odometer reading in miles")
    parser.add_argument("--fuel", required=True)
    parser.add_argument("--transmission", required=True)
    parser.add_argument("--exterior", default="other")
    parser.add_argument("--interior", default="other")
    parser.add_argument("--horsepower", default="")
    parser.add_argument("--engine-liters", default="")
    parser.add_argument("--accident", action="store_true", help="Accident or damage was reported")
    parser.add_argument("--clean-title", action="store_true")
    args = parser.parse_args()
    try:
        price = predict_price(load_model(), **vars(args))
    except FileNotFoundError:
        parser.error("No saved model. Run python train.py or open the app to train it.")
    except ValueError as error:
        parser.error(str(error))
    print(f"{price:.2f}")


if __name__ == "__main__":
    main()
