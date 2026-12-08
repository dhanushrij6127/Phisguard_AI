import csv

target = "Congratulations! Get 70 percent off on selected products today."

with open("datasets/sms/sms_cleaned.csv",
          "r", encoding="utf-8-sig", newline="") as file:

    reader = csv.DictReader(file)

    print("\n========== SIMILAR TRAINING MESSAGES ==========\n")

    count = 0

    for row in reader:
        message = row["TEXT"]

        if any(word in message.lower()
               for word in ["congratulations", "percent off",
                             "selected products", "discount"]):

            print("LABEL:", row["LABEL"])
            print("MESSAGE:", message)
            print("-" * 60)

            count += 1

            if count == 30:
                break

print("\nTotal displayed:", count)