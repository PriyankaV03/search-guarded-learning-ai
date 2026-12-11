
def show_types(obj, name):
    print(f"\n=== {name}: {type(obj).__name__} ===")
    for key, value in vars(obj).items():
        print(f"{key:20} {type(value).__name__:15} {str(value)[:60]}")

