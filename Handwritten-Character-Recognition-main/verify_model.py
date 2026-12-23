import numpy as np
import tensorflow as tf
from emnist import extract_test_samples

# EMNIST Balanced mapping
EMNIST_CLASSES = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't'
]

def main():
    print("Loading trained model...")
    model = tf.keras.models.load_model('models/scriptsense_model.h5')
    
    print("Loading EMNIST Balanced test dataset for verification...")
    x_test, y_test = extract_test_samples('balanced')
    
    # Preprocess test images same as training
    x_test_norm = x_test.astype('float32') / 255.0
    x_test_input = np.expand_dims(x_test_norm, axis=-1)

    print("\nVerifying Predictions on Dataset Samples:")
    print("-" * 60)
    print(f"{'Sample Index':<15}{'True Label (Class ID)':<25}{'True Char':<12}{'Predicted Char':<15}{'Status'}")
    print("-" * 60)

    # Let's verify a mix of digits and letters
    # EMNIST Balanced classes:
    # 0-9: digits
    # 10-35: uppercase letters
    # 36-46: lowercase letters
    
    # We will find indices for a few specific characters to test
    tested_classes = {}
    test_indices = []
    
    for idx, label in enumerate(y_test):
        if label not in tested_classes:
            tested_classes[label] = []
        if len(tested_classes[label]) < 1: # Get 1 sample per class
            tested_classes[label].append(idx)
            test_indices.append(idx)
        if len(test_indices) >= 15: # Test 15 distinct characters
            break

    correct_count = 0
    for idx in test_indices:
        img_tensor = np.expand_dims(x_test_input[idx], axis=0)
        label_id = y_test[idx]
        true_char = EMNIST_CLASSES[label_id]
        
        predictions = model.predict(img_tensor, verbose=0)
        pred_id = np.argmax(predictions[0])
        pred_char = EMNIST_CLASSES[pred_id]
        
        status = "CORRECT" if true_char == pred_char else "INCORRECT"
        if true_char == pred_char:
            correct_count += 1
            
        print(f"{idx:<15}{label_id:<25}{true_char:<12}{pred_char:<15}{status}")
        
    print("-" * 60)
    print(f"Verification Results: {correct_count}/{len(test_indices)} predicted correctly.")
    print("Verification completed successfully!")

if __name__ == '__main__':
    main()
