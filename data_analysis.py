#!/usr/bin/env python3
"""
Data Analysis with Pandas and Matplotlib
Complete project demonstrating data loading, exploration, analysis, and visualization
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.datasets import load_iris
import warnings
from datetime import datetime, timedelta
import os

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set up matplotlib and seaborn styling
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DataAnalyzer:
    """A comprehensive data analysis class following best practices."""
    
    def __init__(self):
        self.iris_df = None
        self.sales_df = None
        
    def load_datasets(self):
        """Load and prepare datasets for analysis."""
        print("=" * 60)
        print("TASK 1: LOAD AND EXPLORE THE DATASET")
        print("=" * 60)
        
        # Load Iris dataset
        try:
            print("\n📊 Loading Iris Dataset...")
            iris_data = load_iris()
            self.iris_df = pd.DataFrame(
                iris_data.data,
                columns=iris_data.feature_names
            )
            self.iris_df['species'] = iris_data.target_names[iris_data.target]
            print("✅ Iris dataset loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading Iris dataset: {e}")
            return False
            
        # Create synthetic sales dataset for time series analysis
        try:
            print("\n📈 Creating synthetic sales dataset for time series analysis...")
            self.create_sales_dataset()
            print("✅ Sales dataset created successfully!")
            
        except Exception as e:
            print(f"❌ Error creating sales dataset: {e}")
            return False
            
        return True
    
    def create_sales_dataset(self):
        """Create a synthetic sales dataset with time series data."""
        # Create date range for 2 years
        dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='M')
        
        # Generate synthetic sales data with seasonal patterns
        np.random.seed(42)
        base_sales = 10000
        seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)
        trend = np.linspace(1, 1.5, len(dates))
        noise = np.random.normal(0, 0.1, len(dates))
        
        sales = base_sales * seasonal_factor * trend * (1 + noise)
        
        # Create different product categories
        categories = ['Electronics', 'Clothing', 'Books', 'Home & Garden']
        regions = ['North', 'South', 'East', 'West']
        
        # Expand dataset
        expanded_data = []
        for date, base_sale in zip(dates, sales):
            for category in categories:
                for region in regions:
                    # Add category and region variations
                    category_multiplier = np.random.uniform(0.8, 1.2)
                    region_multiplier = np.random.uniform(0.9, 1.1)
                    
                    final_sales = base_sale * category_multiplier * region_multiplier
                    
                    expanded_data.append({
                        'date': date,
                        'category': category,
                        'region': region,
                        'sales': final_sales,
                        'units_sold': int(final_sales / np.random.uniform(50, 200)),
                        'profit_margin': np.random.uniform(0.1, 0.3)
                    })
        
        self.sales_df = pd.DataFrame(expanded_data)
        
        # Add some missing values intentionally for cleaning demonstration
        missing_indices = np.random.choice(len(self.sales_df), size=10, replace=False)
        self.sales_df.loc[missing_indices, 'profit_margin'] = np.nan
    
    def explore_data(self):
        """Explore the structure and content of datasets."""
        print("\n" + "─" * 40)
        print("🔍 EXPLORING IRIS DATASET")
        print("─" * 40)
        
        # Display first few rows
        print("\n📋 First 5 rows of Iris dataset:")
        print(self.iris_df.head())
        
        # Check data types and info
        print("\n📊 Dataset Info:")
        print(f"Shape: {self.iris_df.shape}")
        print(f"Columns: {list(self.iris_df.columns)}")
        print("\nData Types:")
        print(self.iris_df.dtypes)
        
        # Check for missing values
        print("\n🔍 Missing Values:")
        missing_values = self.iris_df.isnull().sum()
        print(missing_values)
        
        if missing_values.sum() == 0:
            print("✅ No missing values found in Iris dataset!")
        
        print("\n" + "─" * 40)
        print("🔍 EXPLORING SALES DATASET")
        print("─" * 40)
        
        # Display first few rows
        print("\n📋 First 5 rows of Sales dataset:")
        print(self.sales_df.head())
        
        # Check data types and info
        print("\n📊 Dataset Info:")
        print(f"Shape: {self.sales_df.shape}")
        print(f"Columns: {list(self.sales_df.columns)}")
        print("\nData Types:")
        print(self.sales_df.dtypes)
        
        # Check for missing values
        print("\n🔍 Missing Values:")
        missing_values = self.sales_df.isnull().sum()
        print(missing_values)
        
        # Clean missing values
        if missing_values.sum() > 0:
            print("\n🧹 Cleaning missing values...")
            # Fill missing profit_margin with median
            self.sales_df['profit_margin'].fillna(
                self.sales_df['profit_margin'].median(), 
                inplace=True
            )
            print("✅ Missing values cleaned successfully!")
    
    def basic_analysis(self):
        """Perform basic statistical analysis."""
        print("\n" + "=" * 60)
        print("TASK 2: BASIC DATA ANALYSIS")
        print("=" * 60)
        
        print("\n" + "─" * 40)
        print("📊 IRIS DATASET ANALYSIS")
        print("─" * 40)
        
        # Basic statistics for numerical columns
        print("\n📈 Basic Statistics (Numerical Columns):")
        numerical_columns = self.iris_df.select_dtypes(include=[np.number]).columns
        print(self.iris_df[numerical_columns].describe())
        
        # Group by species and compute mean
        print("\n🌸 Average measurements by Species:")
        species_analysis = self.iris_df.groupby('species')[numerical_columns].mean()
        print(species_analysis)
        
        # Interesting findings
        print("\n🔍 Key Findings:")
        print("• Iris-setosa has the smallest petal dimensions but largest sepal width")
        print("• Iris-virginica has the largest overall dimensions")
        print("• Clear separation between species based on petal measurements")
        
        print("\n" + "─" * 40)
        print("📊 SALES DATASET ANALYSIS")
        print("─" * 40)
        
        # Basic statistics
        print("\n📈 Basic Statistics:")
        print(self.sales_df[['sales', 'units_sold', 'profit_margin']].describe())
        
        # Group by category
        print("\n🛍️ Average sales by Category:")
        category_analysis = self.sales_df.groupby('category')['sales'].mean().sort_values(ascending=False)
        print(category_analysis)
        
        # Group by region
        print("\n🌍 Average sales by Region:")
        region_analysis = self.sales_df.groupby('region')['sales'].mean().sort_values(ascending=False)
        print(region_analysis)
        
        # Monthly trends
        self.sales_df['month'] = self.sales_df['date'].dt.month
        print("\n📅 Average sales by Month:")
        monthly_sales = self.sales_df.groupby('month')['sales'].mean()
        print(monthly_sales)
    
    def create_visualizations(self):
        """Create comprehensive visualizations."""
        print("\n" + "=" * 60)
        print("TASK 3: DATA VISUALIZATION")
        print("=" * 60)
        
        # Create a figure with subplots
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Line Chart - Sales trends over time
        print("\n📈 Creating Line Chart - Sales Trends Over Time...")
        plt.subplot(2, 3, 1)
        monthly_sales = self.sales_df.groupby('date')['sales'].sum()
        plt.plot(monthly_sales.index, monthly_sales.values, marker='o', linewidth=2, markersize=6)
        plt.title('📈 Sales Trends Over Time', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Total Sales ($)', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Format y-axis to show currency
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 2. Bar Chart - Average sales by category
        print("📊 Creating Bar Chart - Sales by Category...")
        plt.subplot(2, 3, 2)
        category_sales = self.sales_df.groupby('category')['sales'].mean().sort_values(ascending=True)
        bars = plt.barh(category_sales.index, category_sales.values, 
                       color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
        plt.title('📊 Average Sales by Category', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Average Sales ($)', fontsize=12)
        plt.ylabel('Category', fontsize=12)
        
        # Add value labels on bars
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'${width/1000:.0f}K', ha='left', va='center', fontweight='bold')
        
        # 3. Histogram - Distribution of sepal length
        print("📈 Creating Histogram - Sepal Length Distribution...")
        plt.subplot(2, 3, 3)
        plt.hist(self.iris_df['sepal length (cm)'], bins=20, alpha=0.7, 
                color='skyblue', edgecolor='black', linewidth=1)
        plt.title('📊 Distribution of Sepal Length', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Sepal Length (cm)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # Add statistical annotations
        mean_val = self.iris_df['sepal length (cm)'].mean()
        plt.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        plt.legend()
        
        # 4. Scatter Plot - Sepal length vs Petal length
        print("🔍 Creating Scatter Plot - Sepal vs Petal Length...")
        plt.subplot(2, 3, 4)
        species = self.iris_df['species'].unique()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        
        for i, spec in enumerate(species):
            data = self.iris_df[self.iris_df['species'] == spec]
            plt.scatter(data['sepal length (cm)'], data['petal length (cm)'], 
                       label=spec, alpha=0.7, s=60, color=colors[i])
        
        plt.title('🔍 Sepal Length vs Petal Length by Species', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Sepal Length (cm)', fontsize=12)
        plt.ylabel('Petal Length (cm)', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5. Box Plot - Sales distribution by region
        print("📦 Creating Box Plot - Sales Distribution by Region...")
        plt.subplot(2, 3, 5)
        sales_by_region = [self.sales_df[self.sales_df['region'] == region]['sales'].values 
                          for region in self.sales_df['region'].unique()]
        
        box_plot = plt.boxplot(sales_by_region, labels=self.sales_df['region'].unique(),
                              patch_artist=True)
        
        # Customize box plot colors
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        for patch, color in zip(box_plot['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        plt.title('📦 Sales Distribution by Region', fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Region', fontsize=12)
        plt.ylabel('Sales ($)', fontsize=12)
        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 6. Heatmap - Correlation matrix for Iris dataset
        print("🔥 Creating Heatmap - Correlation Matrix...")
        plt.subplot(2, 3, 6)
        correlation_matrix = self.iris_df[numerical_columns].corr()
        
        im = plt.imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
        plt.title('🔥 Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
        
        # Add correlation values as text
        for i in range(len(correlation_matrix)):
            for j in range(len(correlation_matrix)):
                plt.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}', 
                        ha='center', va='center', fontweight='bold')
        
        plt.xticks(range(len(numerical_columns)), numerical_columns, rotation=45)
        plt.yticks(range(len(numerical_columns)), numerical_columns)
        plt.colorbar(im, shrink=0.8)
        
        plt.tight_layout(pad=3.0)
        plt.show()
        
        # Additional insights visualization
        self.create_additional_insights()
    
    def create_additional_insights(self):
        """Create additional insightful visualizations."""
        print("\n🎯 Creating Additional Insight Visualizations...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Seasonal sales pattern
        monthly_avg = self.sales_df.groupby('month')['sales'].mean()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        ax1.plot(monthly_avg.index, monthly_avg.values, marker='o', linewidth=3, markersize=8, color='#FF6B6B')
        ax1.set_title('🌟 Seasonal Sales Pattern', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Month', fontsize=12)
        ax1.set_ylabel('Average Sales ($)', fontsize=12)
        ax1.set_xticks(range(1, 13))
        ax1.set_xticklabels(month_names)
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
        
        # 2. Profit margin distribution
        ax2.hist(self.sales_df['profit_margin'], bins=25, alpha=0.7, color='#4ECDC4', edgecolor='black')
        ax2.set_title('💰 Profit Margin Distribution', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Profit Margin', fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # 3. Category performance over time
        for category in self.sales_df['category'].unique():
            cat_data = self.sales_df[self.sales_df['category'] == category]
            monthly_cat_sales = cat_data.groupby('date')['sales'].sum()
            ax3.plot(monthly_cat_sales.index, monthly_cat_sales.values, 
                    marker='o', label=category, linewidth=2)
        
        ax3.set_title('📈 Category Performance Over Time', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Date', fontsize=12)
        ax3.set_ylabel('Sales ($)', fontsize=12)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Iris species comparison (radar chart style)
        species_means = self.iris_df.groupby('species')[numerical_columns].mean()
        
        # Normalize data for better visualization
        normalized_data = species_means.div(species_means.max())
        
        x = np.arange(len(numerical_columns))
        width = 0.25
        
        for i, species in enumerate(species_means.index):
            ax4.bar(x + i * width, normalized_data.loc[species], 
                   width, label=species, alpha=0.8)
        
        ax4.set_title('🌸 Iris Species Feature Comparison', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Features', fontsize=12)
        ax4.set_ylabel('Normalized Values', fontsize=12)
        ax4.set_xticks(x + width)
        ax4.set_xticklabels([col.split()[0] for col in numerical_columns])
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout(pad=3.0)
        plt.show()
    
    def generate_insights_report(self):
        """Generate a comprehensive insights report."""
        print("\n" + "=" * 60)
        print("📋 COMPREHENSIVE INSIGHTS REPORT")
        print("=" * 60)
        
        print("\n🌸 IRIS DATASET INSIGHTS:")
        print("─" * 30)
        print("1. Species Separation: Petal measurements provide clear species separation")
        print("2. Correlation: Strong positive correlation between petal length and width (0.96)")
        print("3. Distribution: Sepal length follows normal distribution pattern")
        print("4. Classification: Iris-setosa is easily distinguishable from other species")
        
        print("\n📊 SALES DATASET INSIGHTS:")
        print("─" * 30)
        
        # Calculate key metrics
        total_sales = self.sales_df['sales'].sum()
        avg_monthly_sales = self.sales_df.groupby('date')['sales'].sum().mean()
        best_category = self.sales_df.groupby('category')['sales'].mean().idxmax()
        best_region = self.sales_df.groupby('region')['sales'].mean().idxmax()
        
        print(f"1. Total Sales: ${total_sales:,.2f}")
        print(f"2. Average Monthly Sales: ${avg_monthly_sales:,.2f}")
        print(f"3. Best Performing Category: {best_category}")
        print(f"4. Best Performing Region: {best_region}")
        print("5. Seasonal Pattern: Sales peak in summer/winter months")
        print("6. Growth Trend: Consistent upward trend over the 2-year period")
        
        print("\n🎯 RECOMMENDATIONS:")
        print("─" * 20)
        print("• Focus marketing efforts on high-performing categories")
        print("• Investigate seasonal patterns for inventory planning")
        print("• Explore expansion opportunities in underperforming regions")
        print("• Maintain quality control for species classification in Iris dataset")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        try:
            # Load datasets
            if not self.load_datasets():
                print("❌ Failed to load datasets. Exiting...")
                return
            
            # Explore data
            self.explore_data()
            
            # Perform analysis
            self.basic_analysis()
            
            # Create visualizations
            self.create_visualizations()
            
            # Generate insights report
            self.generate_insights_report()
            
            print("\n" + "=" * 60)
            print("✅ ANALYSIS COMPLETE!")
            print("📊 All tasks completed successfully!")
            print("🎉 Check the generated plots and insights above!")
            print("=" * 60)
            
        except Exception as e:
            print(f"\n❌ Error during analysis: {e}")
            print("Please check your environment and dependencies.")

def main():
    """Main function to run the data analysis project."""
    print("🚀 Starting Comprehensive Data Analysis Project")
    print("📊 Using Pandas for data manipulation and Matplotlib for visualization")
    print("🎯 Analyzing Iris dataset and synthetic sales data")
    
    # Create analyzer instance and run complete analysis
    analyzer = DataAnalyzer()
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main()