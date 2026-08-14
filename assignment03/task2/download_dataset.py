"""Script to download and prepare Amazon Shopping Queries Dataset."""
import os
import sys
import json
import zipfile
import urllib.request
from pathlib import Path

import pandas as pd


def download_dataset(output_dir: str = "data/shopping_queries_dataset"):
    """Download Amazon Shopping Queries Dataset from GitHub."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Amazon Shopping Queries Dataset Download")
    print("=" * 60)
    
    # GitHub raw content URLs for the dataset files
    github_base = "https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset"
    
    # Download train file
    train_url = f"{github_base}/shopping_queries_dataset_train.csv"
    train_file = output_path / "shopping_queries_dataset_train.csv"
    
    print(f"\n[1/3] Downloading training dataset...")
    print(f"URL: {train_url}")
    try:
        urllib.request.urlretrieve(train_url, train_file)
        print(f"✓ Downloaded to {train_file}")
    except Exception as e:
        print(f"✗ Failed to download: {e}")
        print("Note: The dataset is large. You can download it manually from:")
        print("https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset")
        return False
    
    # Download test file
    test_url = f"{github_base}/shopping_queries_dataset_test.csv"
    test_file = output_path / "shopping_queries_dataset_test.csv"
    
    print(f"\n[2/3] Downloading test dataset...")
    print(f"URL: {test_url}")
    try:
        urllib.request.urlretrieve(test_url, test_file)
        print(f"✓ Downloaded to {test_file}")
    except Exception as e:
        print(f"✗ Failed to download: {e}")
    
    # Verify and prepare the data
    print(f"\n[3/3] Preparing dataset...")
    
    # Load training data
    if train_file.exists():
        try:
            df_train = pd.read_csv(train_file)
            print(f"✓ Train dataset: {len(df_train)} rows")
            print(f"  Columns: {list(df_train.columns)}")
            
            # Create combined dataset for easier processing
            combined_file = output_path / "combined_dataset.csv"
            df_train.to_csv(combined_file, index=False)
            print(f"✓ Created combined dataset: {combined_file}")
            
            return True
        except Exception as e:
            print(f"✗ Error processing train data: {e}")
            return False
    else:
        print(f"✗ Train file not found")
        return False


def create_sample_dataset(output_dir: str = "data/shopping_queries_dataset"):
    """Create a sample dataset if download fails."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("\nCreating sample dataset for testing...")
    
    # Create a larger sample dataset with diverse product categories
    sample_data = {
        'query': [
            'wireless bluetooth headphones noise cancellation',
            'laptop stand adjustable ergonomic',
            'phone case iphone 14 protective clear',
            'coffee maker automatic programmable timer',
            'yoga mat non slip thick exercise',
            'portable charger fast charging power bank',
            'office desk lamp led brightness control',
            'keyboard mechanical gaming rgb backlit',
            'computer mouse wireless silent click',
            'monitor stand riser adjustable height',
        ] * 10,
        'product_title': [
            'Sony WH-1000XM4 Wireless Noise Cancelling Headphones',
            'Rain Design mStand Laptop Stand Aluminum',
            'Spigen Ultra Hybrid Case for iPhone 14 Pro Max',
            'Keurig K-Elite Single-Serve Coffee Maker Programmable',
            'Gaiam Essentials Thick Yoga Mat Non-Slip',
            'Anker PowerCore 26800mAh Portable Charger Power Bank',
            'BenQ e-Reading Lamp LED Eye-care Desk Lamp',
            'Corsair K95 RGB Platinum Mechanical Gaming Keyboard',
            'Logitech MX Master 3 Advanced Wireless Mouse',
            'AmazonBasics Monitor Stand Riser Adjustable 3-Tier',
        ] * 10,
        'product_description': [
            'Industry-leading noise cancelling, premium sound quality, 30-hour battery life, touch controls',
            'Ergonomic aluminum design, supports MacBook and laptops, sturdy construction',
            'Military-grade protection, crystal clear transparency, shock absorption, wireless charging compatible',
            'Brew single cups or travel mugs, strong brew option, 48-oz water reservoir, programmable',
            'Extra thick cushioning, non-slip base, durable material, includes carrying strap',
            'High-speed charging support, compact size, LED display, multiple charging ports',
            'LED technology reduces eye strain, adjustable brightness, USB charging port',
            'Mechanical switches, RGB lighting, programmable keys, premium build quality',
            'Advanced tracking, silent clicking, 8K DPI sensor, multi-device connectivity',
            'Metal mesh construction, adjustable shelves, supports up to 50 lbs, cable management',
        ] * 10,
        'relevance_label': [5, 5, 4, 4, 5, 4, 4, 5, 5, 4] * 10,
    }
    
    df = pd.DataFrame(sample_data)
    
    # Save as CSV
    output_file = output_path / "combined_dataset.csv"
    df.to_csv(output_file, index=False)
    print(f"✓ Sample dataset created: {output_file}")
    print(f"  Total samples: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    
    return True


if __name__ == "__main__":
    # Try to download the real dataset
    success = download_dataset()
    
    # If download fails, create a sample dataset
    if not success:
        print("\n" + "=" * 60)
        print("Creating fallback sample dataset...")
        print("=" * 60)
        create_sample_dataset()
        print("\n⚠️  Using sample dataset. For production use, download the real dataset from:")
        print("   https://github.com/amazon-science/esci-data")
    
    print("\n✓ Dataset preparation complete!")
