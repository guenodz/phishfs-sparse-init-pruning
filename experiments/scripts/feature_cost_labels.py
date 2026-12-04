"""Write configs/feature_cost.csv: extraction-cost tier of every feature of the six datasets.

Tiers (cheapest first):
  url      computed from the URL string alone (static lists such as TLDs, brands or shortener
           domains allowed); no network access.
  page     needs a request to the website itself: HTML/JavaScript content, redirects, TLS
           certificate, response time, robots.txt.
  external needs a lookup at a third party: WHOIS, DNS/ASN, search-engine index, traffic or
           page rank, phishing blacklists/statistical reports.
Labels follow the feature groups given by each dataset's authors; per-feature exceptions are
listed below with their reason. Run from experiments/: uv run --locked python scripts/feature_cost_labels.py
"""
from __future__ import annotations

import csv
from pathlib import Path

from phishfs.analysis.load import load_feature_names

OUT = Path("configs/feature_cost.csv")

PAGE, EXT = "page", "external"

RULES: dict[str, dict[str, tuple[str, str]]] = {
    # Hannousse & Yahiouche (2021): URL-based, content-based and external groups.
    "hannousse2021": {
        **{f: (PAGE, "HTTP request (redirect chain)") for f in
           ["nb_redirection", "nb_external_redirection"]},
        **{f: (PAGE, "content-based (HTML)") for f in
           ["nb_hyperlinks", "ratio_intHyperlinks", "ratio_extHyperlinks", "nb_extCSS",
            "ratio_extRedirection", "ratio_extErrors", "login_form", "external_favicon",
            "links_in_tags", "ratio_intMedia", "ratio_extMedia", "iframe", "popup_window",
            "safe_anchor", "onmouseover", "right_clic", "empty_title", "domain_in_title",
            "domain_with_copyright"]},
        **{f: (EXT, "WHOIS") for f in
           ["whois_registered_domain", "domain_registration_length", "domain_age"]},
        "web_traffic": (EXT, "traffic rank service"),
        "dns_record": (EXT, "DNS lookup"),
        "google_index": (EXT, "search-engine index"),
        "page_rank": (EXT, "page-rank service"),
        "statistical_report": (EXT, "phishing statistics report (host/IP blacklist)"),
    },
    # Prasad & Chandra (2024): URL features and HTML/page features; no third-party lookups.
    "phiusiil": {f: (PAGE, "page/HTML feature") for f in
                 ["LineOfCode", "LargestLineLength", "HasTitle", "DomainTitleMatchScore",
                  "URLTitleMatchScore", "HasFavicon", "Robots", "IsResponsive",
                  "NoOfURLRedirect", "NoOfSelfRedirect", "HasDescription", "NoOfPopup",
                  "NoOfiFrame", "HasExternalFormSubmit", "HasSocialNet", "HasSubmitButton",
                  "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
                  "HasCopyrightInfo", "NoOfImage", "NoOfCSS", "NoOfJS", "NoOfSelfRef",
                  "NoOfEmptyRef", "NoOfExternalRef"]},
    # Tan (2018): URL and HTML features, designed without third-party services.
    "tan2018": {f: (PAGE, "HTML feature") for f in
                ["EmbeddedBrandName", "PctExtHyperlinks", "PctExtResourceUrls", "ExtFavicon",
                 "InsecureForms", "RelativeFormAction", "ExtFormAction", "AbnormalFormAction",
                 "PctNullSelfRedirectHyperlinks", "FrequentDomainNameMismatch",
                 "FakeLinkInStatusBar", "RightClickDisabled", "PopUpWindow",
                 "SubmitInfoToEmail", "IframeOrFrame", "MissingTitle", "ImagesOnlyInForm",
                 "PctExtResourceUrlsRT", "AbnormalExtFormActionR", "ExtMetaScriptLinkRT",
                 "PctExtNullSelfRedirectHyperlinksRT"]},
    # Mohammad et al. (2014): address-bar, abnormal, HTML/JavaScript and domain groups.
    "uci_phish": {
        "SSLfinal_State": (PAGE, "TLS certificate of the site"),
        "port": (PAGE, "probes the server's open ports"),
        **{f: (PAGE, "abnormal / HTML-JavaScript group") for f in
           ["Favicon", "Request_URL", "URL_of_Anchor", "Links_in_tags", "SFH",
            "Submitting_to_email", "Redirect", "on_mouseover", "RightClick", "popUpWidnow",
            "Iframe"]},
        "Abnormal_URL": (EXT, "compares host name with WHOIS identity"),
        **{f: (EXT, "WHOIS") for f in ["Domain_registeration_length", "age_of_domain"]},
        "DNSRecord": (EXT, "DNS lookup"),
        "web_traffic": (EXT, "traffic rank service"),
        "Page_Rank": (EXT, "page-rank service"),
        "Google_Index": (EXT, "search-engine index"),
        "Links_pointing_to_page": (EXT, "backlink search"),
        "Statistical_report": (EXT, "phishing statistics report (host/IP blacklist)"),
    },
    # Vrbancic et al. (2020): URL-part features plus 'resolving URL and external services'.
    "vrbancic2020": {
        **{f: (PAGE, "request to the site") for f in
           ["time_response", "tls_ssl_certificate", "qty_redirects"]},
        **{f: (EXT, "DNS/ASN lookup") for f in
           ["domain_spf", "asn_ip", "qty_ip_resolved", "qty_nameservers", "qty_mx_servers",
            "ttl_hostname"]},
        **{f: (EXT, "WHOIS") for f in ["time_domain_activation", "time_domain_expiration"]},
        **{f: (EXT, "search-engine index") for f in ["url_google_index", "domain_google_index"]},
        "url_shortened": (EXT, "listed by the authors as an external-service feature"),
    },
}


def main() -> None:
    names = load_feature_names("results_confirm", "main")
    rules = {**RULES, "phiusiil_nosim": RULES["phiusiil"]}
    rows = []
    for ds in sorted(names):
        unknown = set(rules[ds]) - set(names[ds])
        assert not unknown, (ds, unknown)
        for f in names[ds]:
            tier, note = rules[ds].get(f, ("url", "lexical URL feature"))
            rows.append({"dataset": ds, "feature": f, "tier": tier, "note": note})
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "feature", "tier", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} features)")


if __name__ == "__main__":
    main()
