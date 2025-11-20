import os
import traceback
import sys

def main():
    model_h5 = "model.h5"
    out_dir = "saved_model_dir"

    if not os.path.isfile(model_h5):
        print(f"Error: cannot find '{model_h5}' in current folder: {os.getcwd()}")
        print("Make sure model.h5 is present and retry.")
        sys.exit(2)

    try:
        print("Importing tensorflow...")
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        print("TensorFlow version:", tf.__version__)
    except Exception as e:
        print("Failed to import TensorFlow in this environment.")
        traceback.print_exc()
        sys.exit(3)

    try:
        print(f"Loading '{model_h5}' ... (this may take a moment)")
        model = load_model(model_h5, compile=False)
        print("Model loaded successfully.")
    except Exception:
        print("Failed to load the HDF5 model. Full traceback below:")
        traceback.print_exc()
        sys.exit(4)

    try:
        # remove existing output dir if exists to avoid partial files
        if os.path.isdir(out_dir):
            print(f"Removing existing folder '{out_dir}' ...")
            import shutil
            shutil.rmtree(out_dir)

        print(f"Saving to SavedModel dir '{out_dir}' ...")
        model.save(out_dir, save_format="tf")
        print(f"Conversion succeeded — saved to ./{out_dir}")
        sys.exit(0)
    except Exception:
        print("Failed to save the model as SavedModel. Full traceback below:")
        traceback.print_exc()
        sys.exit(5)


if __name__ == "__main__":
    main()
