from typing import Any


class CarToBePredicted:
    """Stores all information for a car whose price is to be predicted."""

    def __init__(
        self,
        brand: str,
        model: str,
        model_year: int,
        milage: str,
        fuel_type: str,
        engine: str,
        transmission: str,
        ext_col: str,
        int_col: str,
        accident: str,
        clean_title: str,
    ) -> None:
        self.brand = brand
        self.model = model
        self.model_year = model_year
        self.milage = milage
        self.fuel_type = fuel_type
        self.engine = engine
        self.transmission = transmission
        self.ext_col = ext_col
        self.int_col = int_col
        self.accident = accident
        self.clean_title = clean_title

    def to_dict(self) -> dict[str, Any]:
        """Returns a dict compatible with clean_car_for_prediction()."""
        return {
            "brand": self.brand,
            "model": self.model,
            "model_year": self.model_year,
            "milage": self.milage,
            "fuel_type": self.fuel_type,
            "engine": self.engine,
            "transmission": self.transmission,
            "ext_col": self.ext_col,
            "int_col": self.int_col,
            "accident": self.accident,
            "clean_title": self.clean_title,
        }


car_to_predict = CarToBePredicted(
    brand="Toyota",
    model="Camry LE",
    model_year=2020,
    milage="45,000 mi.",
    fuel_type="Gasoline",
    engine="203.0HP 2.5L 4 Cylinder Engine",
    transmission="8-Speed Automatic",
    ext_col="Silver",
    int_col="Black",
    accident="No accidents",
    clean_title="Yes",
)
