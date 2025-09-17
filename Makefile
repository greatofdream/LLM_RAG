.PHONY: all
all: data_base/knowledge_db/pumkin_book/pumpkin_book.pdf data_base/knowledge_db/prompt_engineering

data_base/knowledge_db/pumkin_book/pumpkin_book.pdf:
	mkdir -p $(@D)
	cd $(@D) && wget -d --header="User-Agent: Mozilla/5.0 (Windows NT 6.0) AppleWebKit/537.11 (KHTML, like Gecko) Chrome/23.0.1271.97 Safari/537.11" --header="Referer: https://codeclips.cc/" --header="Accept-Encoding: compress, gzip" https://github.com/datawhalechina/pumpkin-book/releases/download/v2.0.0/pumpkin_book.pdf
data_base/knowledge_db/prompt_engineering:
	mkdir -p $@
	cd data_base && git clone git@github.com:datawhalechina/llm-cookbook.git
	cd $@ && cp ../../llm-cookbook/docs/C1/*.md .
