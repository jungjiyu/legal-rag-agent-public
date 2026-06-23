import fnmatch
import os


class ProjectExporter:
    # 결과 파일명
    OUTPUT_FILE = "project_context.txt"

    # 기본적으로 제외할 디렉토리/파일 (Python/AI 프로젝트 환경 반영)
    DEFAULT_IGNORES = {
        ".git",
        ".idea",
        ".vscode",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "build",
        "dist",
        "*.egg-info",
        "artifacts",  # 생성된 데이터/인덱스 제외
        OUTPUT_FILE,
        ".DS_Store",
        "data",
    }

    # 텍스트 파일로 간주할 확장자 (현재 프로젝트 스택 반영)
    TEXT_EXTENSIONS = {
        "py",
        "java",
        "js",
        "ts",
        "html",
        "css",
        "json",
        "yaml",
        "yml",
        "toml",
        "xml",
        "properties",
        "sql",
        "md",
        "txt",
        "csv",
        "log",
        "sh",
        "bat",
        "Makefile",
        "Dockerfile",
    }

    # 확장자가 없어도 포함할 파일명
    INCLUDE_FILES = {"Makefile", "Dockerfile", "Procfile", ".env.example", ".gitignore"}

    def __init__(self, root_dir="."):
        self.root_dir = os.path.abspath(root_dir)
        self.gitignore_patterns = self._load_gitignore()

    def _load_gitignore(self):
        """.gitignore 파일을 읽어 패턴 리스트를 반환합니다."""
        patterns = []
        gitignore_path = os.path.join(self.root_dir, ".gitignore")

        if os.path.exists(gitignore_path):
            try:
                with open(gitignore_path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            patterns.append(line)
                print(".gitignore 파일을 발견하여 규칙을 적용합니다.")
            except Exception as e:
                print(f".gitignore 읽기 실패: {e}")
        return patterns

    def _should_ignore(self, path):
        """파일이나 디렉토리가 제외 대상인지 확인합니다."""
        name = os.path.basename(path)

        # 1. 기본 제외 목록 확인 (정확한 일치)
        if name in self.DEFAULT_IGNORES:
            return True

        # 2. 기본 제외 목록 확인 (와일드카드 패턴)
        for ignore in self.DEFAULT_IGNORES:
            if fnmatch.fnmatch(name, ignore):
                return True

        # 3. .gitignore 패턴 확인 (상대 경로 기준)
        rel_path = os.path.relpath(path, self.root_dir)
        # 윈도우 경로(\)를 유닉스 스타일(/)로 변환
        rel_path = rel_path.replace(os.sep, "/")

        for pattern in self.gitignore_patterns:
            # 간단한 glob 매칭 (폴더인 경우 /** 처리 등은 fnmatch가 단순화해서 처리)
            if fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(name, pattern):
                return True

        return False

    def _is_text_file(self, filename):
        """텍스트 파일인지 확인합니다."""
        if filename in self.INCLUDE_FILES:
            return True

        if "." not in filename:
            return False

        ext = filename.split(".")[-1].lower()
        return ext in self.TEXT_EXTENSIONS

    def export(self):
        """프로젝트 전체 내용을 하나의 파일로 추출합니다."""
        output_path = os.path.join(self.root_dir, self.OUTPUT_FILE)

        print(f"프로젝트 추출을 시작합니다... (Target: {self.OUTPUT_FILE})")

        try:
            with open(output_path, "w", encoding="utf-8") as out_f:
                for root, dirs, files in os.walk(self.root_dir):
                    # 제외할 디렉토리 필터링 (in-place modification for os.walk)
                    dirs[:] = [
                        d
                        for d in dirs
                        if not self._should_ignore(os.path.join(root, d))
                    ]

                    for file in files:
                        file_path = os.path.join(root, file)

                        if self._should_ignore(file_path):
                            continue

                        if self._is_text_file(file):
                            self._write_file_content(out_f, file_path)

            print(f"완료! '{self.OUTPUT_FILE}' 파일이 생성되었습니다.")

        except Exception as e:
            print(f"오류 발생: {e}")

    def _write_file_content(self, writer, file_path):
        """개별 파일 내용을 씁니다."""
        rel_path = os.path.relpath(file_path, self.root_dir)

        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()

            writer.write(f"## File Path: {rel_path}\n")
            writer.write(content)
            writer.write("\n")

        except UnicodeDecodeError:
            print(f"바이너리 파일로 추정되어 건너뜀: {rel_path}")
        except Exception as e:
            print(f"파일 읽기 실패 ({rel_path}): {e}")


if __name__ == "__main__":
    exporter = ProjectExporter(".")
    exporter.export()
