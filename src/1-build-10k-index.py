import lib
import gzip
import requests
import time
from lib import helpers
from pathlib import Path
from pymongo import UpdateOne

def get_index_files():
    sec_headers = helpers.get_sec_headers()
    years = helpers.get_years()
    quarters = helpers.get_quarters()
    outfile = '../data/index'

    for year in years:
        for quarter in quarters:
            try:
                url_gz = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.gz"
                response = requests.get(url_gz, headers=sec_headers)

                # this is because sec has a rps limit of 10
                time.sleep(0.1)
                if response.status_code == 200:
                    data = gzip.decompress(response.content)

                    # I used latin and not utf8 since sec sometimes contains non utf8 characters
                    text = data.decode('latin-1')
                    Path(f'{outfile}/{year}').mkdir(parents=True, exist_ok=True)
                    with open(f'{outfile}/{year}/Q{quarter}.txt', 'w') as f:
                        f.write(text)
                    print(f"Loaded index file for {year}/Q{quarter} into /data/index/{year}/Q{quarter}.txt")

            except Exception as e:
                print(f"ERROR:\n\nFile:\n/src/1-build-10k-index.py\nFunction:\nget_index_files()\nError:\n{e}")
                continue


def parse_index_files():
    sec_headers = helpers.get_sec_headers()
    years = helpers.get_years()
    quarters = helpers.get_quarters()
    outfile = '../data/index'
    database = helpers.get_mongodb()
    indexes = database['indexes']

    for year in years:
        for quarter in quarters:
            try:
                current_fp = f"{outfile}/{year}/Q{quarter}.txt"
                with open(current_fp, 'r') as f:
                    data = f.readlines()

                    # find start of parser
                    start_idx = 1
                    for line in data:
                        if "CIK|Company Name|Form Type|Date Filed|Filename" in line:
                            start_idx += 1
                            break
                    if start_idx == 1:
                        raise Exception(f"Impossibnle condition for parse_index_files() while parsing index file: {current_fp}")

                    # iterate through each line
                    agg = []
                    for line in data[start_idx:]:
                        try:
                            line = line.split("|")
                            form_type = line[2]
                            if form_type != "10-K":
                                continue

                            cik = line[0]

                            doc_data = {
                                "year": year,
                                "quarter": quarter,
                                "cik": cik,
                                "zcik": cik.zfill(10),
                                "cname": line[1],
                                "form_type": form_type,
                                "date_filed": line[3],
                                "fp": line[4].rstrip()
                            }

                            agg.append(
                                UpdateOne(
                                    filter={'cik': cik, 'year': year},
                                    update={'$set': doc_data},
                                    upsert=True
                                )
                            )
                        except Exception as e:
                            continue
                    if agg:
                        indexes.bulk_write(agg, ordered=False)
            except Exception as e:
                print(f"ERROR:\n\nFile:\n/src/1-build-10k-index.py\nFunction:\nparse_index_files()\nError:\n{e}")
                continue


parse_index_files()



