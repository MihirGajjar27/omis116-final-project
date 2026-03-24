import json
import pymongo
import warnings
import sec_parser as sp

# Allows us to get the headers to use for sec requests
# NOTE: I've redacted my personal info so you should probably change it to yours if you'd like to test it
def get_sec_headers():
    return { 'User-Agent': "firstname email@email.com", "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov" }


# All of the filings years to process from the index files
def get_years():
    return [1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


# All of the quarters to process for index files
def get_quarters():
    return [1, 2, 3, 4]


def get_mongodb():
    client = pymongo.MongoClient("mongodb://localhost:27017/")
    db = client['omis116']
    return db


def parse_sec_txt_to_json(txt_path, include_contents=True, include_previews=False):
    from edgar.sgml import FilingSGML

    sgml = FilingSGML.from_source(txt_path)
    html = sgml.html()
    parser = sp.Edgar10QParser()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid section type --")
        elements = parser.parse(html)

    tree = sp.TreeBuilder().build(elements)

    node_id = {}
    out_nodes = []

    i = 0
    for node in tree.nodes:
        node_id[id(node)] = i
        i += 1

    for node in tree.nodes:
        parent = node.parent
        out_nodes.append({
            "id": node_id[id(node)],
            "parent_id": node_id.get(id(parent)) if parent else None,
            "element": node.semantic_element.to_dict(
                include_contents=include_contents,
                include_previews=include_previews
            )
        })
    return {
        "ok": True,
        "source_path": txt_path,
        "node_count": len(out_nodes),
        "nodes": out_nodes
    }

