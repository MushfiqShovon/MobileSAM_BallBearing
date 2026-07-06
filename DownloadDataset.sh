mkdir -p figshare_downloads
cd figshare_downloads

for ID in 25335076 26197928 26421013; do
    mkdir -p "$ID"
    echo "Downloading Figshare article $ID ..."

    curl -s "https://api.figshare.com/v2/articles/$ID" \
    | jq -r '.files[] | [.name, .download_url] | @tsv' \
    | while IFS=$'\t' read -r NAME URL; do
        echo "  -> $NAME"
        wget -c -O "$ID/$NAME" "$URL"
    done
done