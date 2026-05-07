import json
import pandas as pd
import os

file_list = [f for f in os.listdir("Data") if f.endswith(".tsv")]

df_list = []
n = 0
for file_name in file_list:
    file_path = os.path.join("Data", file_name)
    df = pd.read_csv(file_path, sep = "\t", usecols = ["Accession ID", "Collection date", "Location", "Lineage"]) 
    # df_edit = df.drop_duplicates(subset = "Accession ID")
    # df_edit = df_edit[df_edit["Location"] != "Europe / United Kingdom"]
    # df_edit["Collection date"] = pd.to_datetime(df_edit["Collection date"], errors = "coerce")
    # df_filtered = df_edit[df_edit["Collection date"].notna() & ~df_edit["Lineage"].str.strip().str.lower().eq("unassigned")]
    df_list.append(df)
    n += 1
    print("Reading file", n, "/", len(file_list))

merged_df = pd.concat(df_list, ignore_index = True)
merged_df2 = merged_df.drop_duplicates(subset = "Accession ID")
merged_df2 = merged_df2[merged_df2["Location"] != "Europe / United Kingdom"]
merged_df2["Collection date"] = pd.to_datetime(merged_df2["Collection date"], errors = "coerce")
df_filtered = merged_df2[merged_df2["Collection date"].notna() & ~merged_df2["Lineage"].str.strip().str.lower().eq("unassigned")]
merged_df_sorted = df_filtered.sort_values(by = "Collection date")

cutoff = pd.to_datetime("2024-12-31")
merged_df_sorted = merged_df_sorted[merged_df_sorted["Collection date"] <= cutoff]

with open("pango_groups_final.json", "r") as f:
    pango_groups = json.load(f)

def map_lineage(lineage):
    for group, prefixes in pango_groups.items():
        if any(lineage.startswith(prefix) for prefix in prefixes):
            return group
    return "Other Lineages"

# temp_df = merged_df_sorted.copy()
# temp_df["Lineage Group"] = temp_df["Lineage"].astype(str).apply(map_lineage)
# temp_df.to_csv(f"all_data.csv", index = False)

merged_df_sorted["Lineage"] = merged_df_sorted["Lineage"].astype(str).apply(map_lineage)
print(merged_df_sorted["Lineage"].value_counts())

region_map = {
    "England": ["England", "Birmingham", "London", "Suffolk"],
    "Wales": ["Wales"],
    "Scotland": ["Scotland"],
    "Northern Ireland": ["Northern Ireland"]
}
def map_location(location):
    if "Europe / United Kingdom" in location and location != "Europe / United Kingdom":
        for region, keywords in region_map.items():
            for keyword in keywords:
                if keyword in location:
                    return region
    return "Unknown"

merged_df_sorted["Location"] = merged_df_sorted["Location"].apply(map_location)
countries = ["England", "Wales", "Scotland", "Northern Ireland"]
countries_dict = {country: pd.DataFrame() for country in countries}
for country in countries:
    countries_dict[country] = merged_df_sorted[merged_df_sorted["Location"] == country]
df_month = merged_df_sorted.copy()
df_month_country = countries_dict.copy()

df_grouped = merged_df_sorted.pivot_table(index = "Collection date", columns = "Lineage", aggfunc = "size", fill_value = 0)
df_grouped = df_grouped.reset_index()

# desired_order = ["Collection date"] + list(pango_groups.keys())
# desired_order_month = list(pango_groups.keys())
# desired_order = ["Early Lineages", "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "GH/490R", "Omicron", "Collection date"][::-1]
# desired_order = ["Early Lineages", "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "GH/490R", "Omicron BA.1", "Omicron BA.2", "Omicron BA.4", "Omicron BA.5", "Omicron BE", "Omicron BF", "Omicron BN", "Omicron BQ", "Omicron CH", "Omicron DV", "Omicron XBB", "Omicron FL", "Omicron HK", "Omicron BA.2.86", "Omicron EG.5", "Omicron EG", "Omicron HV", "Omicron JD", "Omicron JF", "Omicron JG", "Omicron JN.1", "Omicron JN", "Omicron KP", "Omicron LB", "Omicron LF", "Omicron XEC", "Omicron LP", "Omicron MV", "Omicron Other", "Collection date"][::-1]
# desired_order = ["Early Lineages", "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "GH/490R", "Omicron BA.1", "Omicron BA.2", "Omicron BA.4", "Omicron BA.5", "Omicron BE + BF", "Omicron BN + BQ", "Omicron CH + DV", "Omicron XBB", "Omicron FL + HK + BA.2.86", "Omicron EG", "Omicron HV + JD + JF + JG",  "Omicron JN", "Omicron LB + LF + KP", "Omicron XEC + LP", "Omicron Other", "Collection date"][::-1]
desired_order = ["Early Lineages", "Alpha", "Delta", "Omicron BA.1", "Omicron BA.2", "Omicron BA.4", "Omicron BA.5", "Omicron BE + BF", "Omicron BN + BQ", "Omicron CH + DV", "Omicron XBB", "Omicron FL + HK + BA.2.86", "Omicron EG", "Omicron HV + JD + JF + JG",  "Omicron JN", "Omicron LB + LF + KP", "Omicron XEC + LP", "Collection date"][::-1]
desired_order = ["Early Lineages", "Alpha", "Delta", "Omicron BA.1", "Omicron BA.2", "Omicron BA.4", "Omicron BA.5", "Omicron BE + BF", "Omicron BN + BQ", "Omicron CH + DV", "Omicron XBB", "Omicron FL", "Omicron EG", "Omicron HK + HV", "Omicron JD + JF + JG", "Omicron JN", "Omicron LB + LF + KP", "Omicron XEC + LP", "Collection date"][::-1]
desired_order = ["Early Lineages", "Alpha", "Delta", "Omicron BA.1", "Omicron BA.2 + BD", "Omicron BA.2.75 + BA.3 + BA.4", "Omicron BA.5", "Omicron BB - BM", "Omicron BN - BZ", "Omicron CA - EZ", "Omicron XBB", "Omicron EG + FA - FZ", "Omicron GA - JZ + BA.2.86", "Omicron JN", "Omicron KA - KZ", "Omicron XEC", "Collection date"][::-1]
# desired_order = ["Early Lineages", "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu", "GH/490R", "Omicron BA.1", "Omicron BA.2", "Omicron BA.4", "Omicron BA.5", "Omicron BF.7", "Omicron BQ.1", "Omicron CH.1", "Omicron XBB", "Omicron HK.3", "Omicron BA.2.86", "Omicron EG.5", "Omicron JN.1", "Omicron KP.2", "Omicron KP.3", "Omicron LB.1", "Omicron XEC", "Omicron LF.7", "Omicron MV.1", "Omicron LP.8", "Omicron B.1.1.529", "Omicron BA", "Omicron BB", "Omicron BC", "Omicron BD", "Omicron BE", "Omicron BF", "Omicron BG", "Omicron BH", "Omicron BJ", "Omicron BK", "Omicron BL", "Omicron BM", "Omicron BN", "Omicron BQ", "Omicron BR", "Omicron BS", "Omicron BT", "Omicron BU", "Omicron BV", "Omicron BW", "Omicron BY", "Omicron CA", "Omicron CB", "Omicron CD", "Omicron CE", "Omicron CG", "Omicron CH", "Omicron CJ", "Omicron CK", "Omicron CL", "Omicron CM", "Omicron CN", "Omicron CP", "Omicron CQ", "Omicron CR", "Omicron CS", "Omicron CT", "Omicron CV", "Omicron CW", "Omicron CY", "Omicron CZ", "Omicron DA", "Omicron DC", "Omicron DE", "Omicron DF", "Omicron DG", "Omicron DJ", "Omicron DK", "Omicron DL", "Omicron DN", "Omicron DP", "Omicron DQ", "Omicron DS", "Omicron DT", "Omicron DU", "Omicron DV", "Omicron DW", "Omicron DY", "Omicron EA", "Omicron EC", "Omicron ED", "Omicron EE", "Omicron EF", "Omicron EG", "Omicron EH", "Omicron EJ", "Omicron EK", "Omicron EL", "Omicron EM", "Omicron EN", "Omicron EQ", "Omicron ER", "Omicron ES", "Omicron ET", "Omicron EU", "Omicron EV", "Omicron EW", "Omicron EZ", "Omicron FA", "Omicron FB", "Omicron FC", "Omicron FD", "Omicron FE", "Omicron FF", "Omicron FG", "Omicron FH", "Omicron FJ", "Omicron FK", "Omicron FL", "Omicron FM", "Omicron FN", "Omicron FP", "Omicron FQ", "Omicron FR", "Omicron FS", "Omicron FT", "Omicron FU", "Omicron FV", "Omicron FW", "Omicron FY", "Omicron FZ", "Omicron GA", "Omicron GB", "Omicron GC", "Omicron GD", "Omicron GE", "Omicron GF", "Omicron GG", "Omicron GJ", "Omicron GK", "Omicron GL", "Omicron GM", "Omicron GN", "Omicron GP", "Omicron GQ", "Omicron GR", "Omicron GS", "Omicron GV", "Omicron GW", "Omicron GY", "Omicron GZ", "Omicron HA", "Omicron HB", "Omicron HC", "Omicron HE", "Omicron HF", "Omicron HG", "Omicron HH", "Omicron HJ", "Omicron HK", "Omicron HN", "Omicron HP", "Omicron HQ", "Omicron HR", "Omicron HS", "Omicron HT", "Omicron HU", "Omicron HV", "Omicron HW", "Omicron HY", "Omicron HZ", "Omicron JA", "Omicron JB", "Omicron JC", "Omicron JD", "Omicron JE", "Omicron JF", "Omicron JG", "Omicron JH", "Omicron JJ", "Omicron JM", "Omicron JN", "Omicron JP", "Omicron JQ", "Omicron KP", "Omicron KQ", "Omicron KR", "Omicron KS", "Omicron KU", "Omicron KV", "Omicron KW", "Omicron KY", "Omicron KZ", "Omicron LA", "Omicron LB", "Omicron LD", "Omicron LE", "Omicron LF", "Omicron LH", "Omicron LP", "Omicron LQ", "Omicron LS", "Omicron LT", "Omicron LU", "Omicron LV", "Omicron LW", "Omicron LY", "Omicron MA", "Omicron MB", "Omicron MC", "Omicron MD", "Omicron MG", "Omicron MH", "Omicron MK", "Omicron ML", "Omicron MM", "Omicron MN", "Omicron ND", "Omicron NL", "Omicron XA", "Omicron XAC", "Omicron XAD", "Omicron XAE", "Omicron XAF", "Omicron XAG", "Omicron XAH", "Omicron XAJ", "Omicron XAK", "Omicron XAL", "Omicron XAM", "Omicron XAN", "Omicron XAS", "Omicron XAU", "Omicron XAV", "Omicron XAY", "Omicron XAZ", "Omicron XB", "Omicron XBB", "Omicron XBC", "Omicron XBD", "Omicron XBE", "Omicron XBF", "Omicron XBG", "Omicron XBH", "Omicron XBJ", "Omicron XBK", "Omicron XBL", "Omicron XBM", "Omicron XBP", "Omicron XBQ", "Omicron XBR", "Omicron XBS", "Omicron XBT", "Omicron XBU", "Omicron XBV", "Omicron XBZ", "Omicron XCA", "Omicron XCC", "Omicron XCF", "Omicron XCG", "Omicron XCH", "Omicron XCK", "Omicron XCL", "Omicron XCM", "Omicron XCP", "Omicron XD", "Omicron XDD", "Omicron XDK", "Omicron XDL", "Omicron XDN", "Omicron XDP", "Omicron XDY", "Omicron XE", "Omicron XF", "Omicron XG", "Omicron XH", "Omicron XJ", "Omicron XK", "Omicron XL", "Omicron XM", "Omicron XP", "Omicron XQ", "Omicron XR", "Omicron XS", "Omicron XT", "Omicron XU", "Omicron XV", "Omicron XW", "Omicron XY", "Omicron XZ", "Collection date"][::-1]
desired_order_month = desired_order.copy()
desired_order_month.remove("Collection date")

# Uk file daily (base)
df_grouped = df_grouped[[col for col in desired_order if col in df_grouped.columns]]
df_grouped.to_csv("UK Data Final/uk.csv", index = False)

# UK file grouped by <day_group> days
day_group = 7
df_grouped["date_group"] = (df_grouped["Collection date"].dt.floor("D") - pd.Timestamp("2020-01-29")).dt.days // day_group
grouped_df = df_grouped.drop(columns = ["Collection date"]).groupby("date_group").sum()
group_start_dates = df_grouped.groupby("date_group")["Collection date"].min()
grouped_df.insert(0, "Collection date", group_start_dates.values)
data_df = grouped_df
data_df.to_csv(f"UK Data Final/uk_{day_group}d.csv", index = False)

# Country files grouped by <day_group> days
for country in countries:
    df_grouped = countries_dict[country].pivot_table(index = "Collection date", columns = "Lineage", aggfunc = "size", fill_value = 0)
    df_grouped = df_grouped.reset_index()
    df_grouped = df_grouped[[col for col in desired_order if col in df_grouped.columns]]
    df_grouped.to_csv(f"UK Data Final/{country.lower().replace(" ", "_")}.csv", index = False)
    data_df = df_grouped.fillna(0)
    data_df["date_group"] = (data_df["Collection date"].dt.floor("D") - pd.Timestamp("2020-01-29")).dt.days // day_group
    grouped_df = data_df.drop(columns = ["Collection date"]).groupby("date_group").sum()
    group_start_dates = data_df.groupby("date_group")["Collection date"].min()
    grouped_df.insert(0, "Collection date", group_start_dates.values)
    data_df = grouped_df
    data_df.to_csv(f"UK Data Final/{country.lower().replace(" ", "_")}_{day_group}d.csv", index = False)

# UK file monthly
df_month["Year-Month"] = df_month["Collection date"].dt.to_period("M")
df_monthly = df_month.pivot_table(index = "Year-Month", columns = "Lineage", aggfunc = "size", fill_value = 0)
df_monthly = df_monthly.reset_index()
df_monthly = df_monthly[["Year-Month"] + [col for col in desired_order_month if col in df_monthly.columns]]
df_monthly.to_csv("UK Data Final/uk_1m.csv", index = False)
print(df_monthly.head())

# Country files monthly
for country in countries:
    df_mothly_country = df_month_country[country].copy()
    df_mothly_country["Year-Month"] = df_mothly_country["Collection date"].dt.to_period("M")
    df_monthly = df_mothly_country.pivot_table(index = "Year-Month", columns = "Lineage", aggfunc = "size", fill_value = 0)
    df_monthly = df_monthly.reset_index()
    df_monthly = df_monthly[["Year-Month"] + [col for col in desired_order_month if col in df_monthly.columns]]
    df_monthly.to_csv(f"UK Data Final/{country.lower().replace(" ", "_")}_1m.csv", index = False)