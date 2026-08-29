with open("gestures.csv") as f:
    for i in range(3):
        print(repr(f.readline()))