import tkinter as tk
from queue import Empty, Queue
from threading import Thread
from tkinter import ttk

from pricing import load_model, predict_price


class PriceApp:
    def __init__(self, root):
        self.root = root
        root.title("Used Car Price Estimator")
        root.configure(background="#161b24")
        root.minsize(560, 520)
        self.artifact = None
        self.results = Queue()
        self.fields = {}
        self.accident = tk.BooleanVar(root)
        self.clean_title = tk.BooleanVar(root, value=True)
        self.status = tk.StringVar(root)
        self.estimate = tk.StringVar(root)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background="#161b24", foreground="#e7edf6", font=("Segoe UI", 10))
        style.configure("TEntry", fieldbackground="#242d3c", insertcolor="#e7edf6", padding=5)
        style.configure("TCombobox", fieldbackground="#242d3c", arrowcolor="#e7edf6", padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#242d3c")],
                  selectbackground=[("readonly", "#242d3c")],
                  selectforeground=[("readonly", "#e7edf6")])
        style.configure("TCheckbutton", indicatorbackground="#242d3c")
        style.map("TCheckbutton", indicatorbackground=[("selected", "#80b4ff")])
        style.configure("TButton", background="#80b4ff", foreground="#111925", padding=(12, 8))
        style.map("TButton", background=[("disabled", "#333d4e"), ("active", "#a7ccff")],
                  foreground=[("disabled", "#b0bbca")])
        style.configure("Heading.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Estimate.TLabel", foreground="#a7ccff", font=("Segoe UI", 24, "bold"))
        root.option_add("*TCombobox*Listbox.background", "#242d3c")
        root.option_add("*TCombobox*Listbox.foreground", "#e7edf6")

        panel = ttk.Frame(root, padding=24)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure((0, 1), weight=1, uniform="fields")
        ttk.Label(panel, text="Used Car Price Estimator", style="Heading.TLabel").grid(
            row=0, columnspan=2, sticky="w", pady=(0, 14)
        )
        for index, (key, label) in enumerate([
            ("brand", "Brand"), ("model", "Model"),
            ("fuel", "Fuel type"), ("transmission", "Transmission"),
            ("exterior", "Exterior colour"), ("interior", "Interior colour"),
            ("year", "Model year"), ("mileage", "Mileage (mi)"),
            ("horsepower", "Horsepower (optional)"), ("engine_liters", "Engine litres (optional)"),
        ]):
            row, column = divmod(index, 2)
            cell = ttk.Frame(panel)
            cell.grid(row=row + 1, column=column, sticky="ew", padx=(0, 12) if not column else 0,
                      pady=(0, 8))
            ttk.Label(cell, text=label).pack(anchor="w")
            field = (ttk.Combobox(cell, state="readonly", width=12) if index < 6
                     else ttk.Entry(cell, width=12))
            field.pack(fill="x", pady=(3, 0))
            self.fields[key] = field

        self.fields["brand"].bind("<<ComboboxSelected>>", self.update_models)
        ttk.Checkbutton(panel, text="Accident or damage reported", variable=self.accident).grid(
            row=6, column=0, sticky="w", pady=6
        )
        ttk.Checkbutton(panel, text="Clean title", variable=self.clean_title).grid(
            row=6, column=1, sticky="w", pady=6
        )
        self.button = ttk.Button(panel, text="Estimate price", command=self.predict)
        self.button.grid(row=7, columnspan=2, sticky="ew", pady=(8, 10))
        ttk.Label(panel, textvariable=self.estimate, style="Estimate.TLabel").grid(
            row=8, columnspan=2, sticky="w"
        )
        status = ttk.Label(panel, textvariable=self.status, justify="left", wraplength=500)
        status.grid(row=9, columnspan=2, sticky="w")
        panel.bind("<Configure>", lambda event: status.configure(wraplength=max(1, event.width - 48)))
        root.bind("<Return>", lambda event: self.button.invoke())
        self.start_loading()

    def start_loading(self):
        self.button.configure(state="disabled", text="Estimate price", command=self.predict)
        self.status.set("Loading the saved model…")
        Thread(target=self.prepare_model, daemon=True).start()
        self.root.after(100, self.check_model)

    def prepare_model(self):
        try:
            try:
                artifact = load_model()
            except FileNotFoundError:
                self.results.put("Training the models for first use…")
                from train import train_models

                artifact = train_models()
            self.results.put(artifact)
        except Exception as error:
            self.results.put(error)

    def check_model(self):
        try:
            result = self.results.get_nowait()
        except Empty:
            self.root.after(100, self.check_model)
            return
        if isinstance(result, str):
            self.status.set(result)
            self.root.after(100, self.check_model)
            return
        if isinstance(result, Exception):
            self.status.set(f"Could not prepare the model. {result}")
            self.button.configure(state="normal", text="Retry", command=self.start_loading)
            return

        self.artifact = result
        choices = result["choices"]
        for field, items in [
            ("brand", list(choices["brand_models"])),
            ("fuel", choices["fuel_type"]), ("transmission", choices["transmission"]),
            ("exterior", choices["ext_col"]), ("interior", choices["int_col"]),
        ]:
            self.fields[field].configure(values=items)
        self.fields["exterior"].set("other")
        self.fields["interior"].set("other")
        earliest, latest = choices["year_range"]
        self.status.set(f"Choose a brand and model. Enter a model year from {earliest} to {latest}.")
        self.button.configure(state="normal")
        self.fields["brand"].focus_set()

    def update_models(self, event=None):
        models = self.artifact["choices"]["brand_models"][self.fields["brand"].get()]
        self.fields["model"].configure(values=models)
        self.fields["model"].set("")

    def predict(self):
        inputs = {key: field.get() for key, field in self.fields.items()}
        try:
            price = predict_price(self.artifact, **inputs, accident=self.accident.get(),
                                  clean_title=self.clean_title.get())
        except ValueError as error:
            self.estimate.set("")
            self.status.set(str(error))
            return
        self.estimate.set(f"${price:,.0f}")
        self.status.set(f"On cars it had not seen, estimates were off by ${self.artifact['mae']:,.0f} on average.")


def main():
    root = tk.Tk()
    PriceApp(root)
    root.mainloop()
