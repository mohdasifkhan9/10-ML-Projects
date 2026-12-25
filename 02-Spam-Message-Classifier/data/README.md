# Dataset Setup — Spam Message Classifier

## Official Dataset
- **Name**: SMS Spam Collection Dataset
- **Source**: UCI Machine Learning Repository
- **URL**: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## How to Download
1. Visit https://archive.ics.uci.edu/dataset/228/sms+spam+collection.
2. Click **Download** to get `sms+spam+collection.zip`.
3. Extract the archive and place the file named `SMSSpamCollection` (tab-separated, no header) into `data/raw/SMSSpamCollection`.

## Expected Location
```
02-Spam-Message-Classifier/
└── data/
    ├── raw/
    │   └── SMSSpamCollection   <-- Required official dataset
    └── sample/
        └── sample_sms.tsv      <-- Small demonstration dataset only
```

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/sample_sms.tsv` contains 30 sample messages solely for testing the code pipeline and exploring the UI before downloading the official UCI dataset.
