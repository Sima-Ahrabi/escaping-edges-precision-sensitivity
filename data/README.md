# Event logs

The logs are not part of this repository. Download the four files from
4TU.ResearchData and place them in this folder without unpacking them.

| Log | File | DOI |
|---|---|---|
| Sepsis | `Sepsis Cases - Event Log.xes.gz` | [10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460) |
| Domestic | `DomesticDeclarations.xes.gz` | [10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5](https://doi.org/10.4121/uuid:3f422315-ed9d-4882-891f-e180b5b4feb5) |
| Permit | `PermitLog.xes.gz` | [10.4121/uuid:ea03d361-a7cd-4f5e-83d8-5fbdf0362550](https://doi.org/10.4121/uuid:ea03d361-a7cd-4f5e-83d8-5fbdf0362550) |
| BPI2017 | `BPI Challenge 2017.xes.gz` | [10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b](https://doi.org/10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b) |

On Linux, check the files with

```
cd data && md5sum -c MD5SUMS.txt
```

To use another folder, set the environment variable `LOG_DIR`. The licence of
each log is given on its 4TU page.
