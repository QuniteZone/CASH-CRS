{
  "ref": "dansbecker/selecting-and-filtering-in-pandas",
  "title": "Selecting and Filtering in Pandas",
  "author": "DanB",
  "source": "import pandas as pd\n\nmelbourne_file_path = '../input/melbourne-housing-snapshot/melb_data.csv'\nmelbourne_data = pd.read_csv(melbourne_file_path) \nprint(melbourne_data.columns)\n# store the series of prices separately as melbourne_price_data.\nmelbourne_price_data = melbourne_data.Price\n# the head command returns the top few lines of data.\nprint(melbourne_price_data.head())\ncolumns_of_interest = ['Landsize', 'BuildingArea']\ntwo_columns_of_data = melbourne_data[columns_of_interest]\ntwo_columns_of_data.describe()"
}