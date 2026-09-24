{
  "ref": "dansbecker/basic-data-exploration",
  "title": "Basic Data Exploration",
  "author": "DanB",
  "source": "import pandas as pd\n# save filepath to variable for easier access\nmelbourne_file_path = '../input/melbourne-housing-snapshot/melb_data.csv'\n# read the data and store data in DataFrame titled melbourne_data\nmelbourne_data = pd.read_csv(melbourne_file_path) \n# print a summary of the data in Melbourne data\nmelbourne_data.describe()"
}