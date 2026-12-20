from common import load_splits, build_model, ARTIFACTS

def main():
    splits = load_splits()
    class_names = splits["train"].class_names
    model = build_model(len(class_names))
    model.summary()
    callbacks = [
        __import__("tensorflow").keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]
    model.fit(splits["train"], validation_data=splits["validation"],
              epochs=15, callbacks=callbacks)
    model.save(ARTIFACTS / "model.keras")
    print("Saved model. Class order:", class_names)

if __name__ == "__main__":
    main()
