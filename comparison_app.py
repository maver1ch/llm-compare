#!/usr/bin/env python3
"""
OCR Comparison Application

Tkinter application for comparing OCR results from OpenAI and Gemini,
with LLM-powered difference detection and manual editing capabilities.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tkinter.scrolledtext import ScrolledText
import pandas as pd
import json
import csv
from pathlib import Path
from PIL import Image, ImageTk
import threading
import asyncio
from typing import Dict, List, Optional, Any

from llm_comparator import LLMComparator, ComparisonResult

class OCRComparisonApp:
    def __init__(self, root):
        """Initialize the OCR Comparison Application."""
        self.root = root
        self.root.title("OCR Comparison Tool - OpenAI vs Gemini")
        self.root.geometry("1400x900")

        # Data storage
        self.csv_data = []
        self.current_index = 0
        self.comparison_results = {}
        self.image_cache = {}

        # Components
        self.comparator = LLMComparator()

        # File paths
        self.script_dir = Path(__file__).parent
        self.csv_file = self.script_dir / "merged_ocr_results.csv"
        self.images_dir = self.script_dir / "Data" / "cut_images_third"
        self.results_file = self.script_dir / "comparison_results.json"

        # Initialize GUI
        self.create_widgets()
        self.load_data()

    def create_widgets(self):
        """Create and layout all GUI widgets."""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")

        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        main_frame.grid_rowconfigure(1, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)

        # Top toolbar
        self.create_toolbar(main_frame)

        # Main content area
        content_frame = ttk.Frame(main_frame)
        content_frame.grid(row=1, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
        content_frame.grid_rowconfigure(0, weight=1)
        content_frame.grid_columnconfigure(1, weight=1)

        # Left panel - Image list
        self.create_left_panel(content_frame)

        # Center panel - Image display
        self.create_center_panel(content_frame)

        # Right panel - Comparison results
        self.create_right_panel(content_frame)

    def create_toolbar(self, parent):
        """Create the top toolbar."""
        toolbar = ttk.Frame(parent)
        toolbar.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 10))

        # Load CSV button
        ttk.Button(toolbar, text="Load CSV",
                  command=self.load_csv_file).pack(side=tk.LEFT, padx=(0, 5))

        # Save results button
        ttk.Button(toolbar, text="Save Results",
                  command=self.save_results).pack(side=tk.LEFT, padx=5)

        # Export button
        ttk.Button(toolbar, text="Export Report",
                  command=self.export_report).pack(side=tk.LEFT, padx=5)

        # Progress label
        self.progress_label = ttk.Label(toolbar, text="Ready")
        self.progress_label.pack(side=tk.RIGHT)

    def create_left_panel(self, parent):
        """Create the left panel with image list."""
        left_frame = ttk.LabelFrame(parent, text="Images", padding="5")
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        left_frame.grid_rowconfigure(0, weight=1)
        left_frame.grid_columnconfigure(0, weight=1)

        # Image list with scrollbar
        list_frame = ttk.Frame(left_frame)
        list_frame.grid(row=0, column=0, sticky="nsew")
        list_frame.grid_rowconfigure(0, weight=1)
        list_frame.grid_columnconfigure(0, weight=1)

        # Treeview for image list
        self.image_tree = ttk.Treeview(list_frame, columns=("Status",), show="tree headings")
        self.image_tree.heading("#0", text="Image")
        self.image_tree.heading("Status", text="Status")
        self.image_tree.column("#0", width=200)
        self.image_tree.column("Status", width=100)

        # Scrollbar for treeview
        tree_scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.image_tree.yview)
        self.image_tree.configure(yscrollcommand=tree_scrollbar.set)

        self.image_tree.grid(row=0, column=0, sticky="nsew")
        tree_scrollbar.grid(row=0, column=1, sticky="ns")

        # Bind selection event
        self.image_tree.bind("<<TreeviewSelect>>", self.on_image_select)

        # Navigation buttons
        nav_frame = ttk.Frame(left_frame)
        nav_frame.grid(row=1, column=0, columnspan=2, pady=(5, 0))

        ttk.Button(nav_frame, text="Previous",
                  command=self.previous_image).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(nav_frame, text="Next",
                  command=self.next_image).pack(side=tk.LEFT)

    def create_center_panel(self, parent):
        """Create the center panel for image display."""
        center_frame = ttk.LabelFrame(parent, text="Current Image", padding="5")
        center_frame.grid(row=0, column=1, sticky="nsew", padx=5)
        center_frame.grid_rowconfigure(0, weight=1)
        center_frame.grid_columnconfigure(0, weight=1)

        # Image display
        self.image_label = ttk.Label(center_frame, text="No image selected")
        self.image_label.grid(row=0, column=0, sticky="nsew")

        # Image info
        self.image_info_label = ttk.Label(center_frame, text="")
        self.image_info_label.grid(row=1, column=0, pady=(5, 0))

    def create_right_panel(self, parent):
        """Create the right panel for comparison results."""
        right_frame = ttk.LabelFrame(parent, text="Comparison Results", padding="5")
        right_frame.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        right_frame.grid_rowconfigure(1, weight=1)
        right_frame.grid_columnconfigure(0, weight=1)

        # Compare button
        compare_frame = ttk.Frame(right_frame)
        compare_frame.grid(row=0, column=0, sticky="ew", pady=(0, 5))

        ttk.Button(compare_frame, text="Compare with LLM",
                  command=self.compare_current).pack(side=tk.LEFT)

        ttk.Button(compare_frame, text="Build Final Output",
                  command=self.build_final_output).pack(side=tk.LEFT, padx=(8, 0))

        self.compare_status = ttk.Label(compare_frame, text="")
        self.compare_status.pack(side=tk.RIGHT)

        # Results notebook
        self.results_notebook = ttk.Notebook(right_frame)
        self.results_notebook.grid(row=1, column=0, sticky="nsew")

        # OpenAI tab
        self.openai_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.openai_frame, text="OpenAI")

        self.openai_text = ScrolledText(self.openai_frame, height=10, wrap=tk.WORD)
        self.openai_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Gemini tab
        self.gemini_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.gemini_frame, text="Gemini")

        self.gemini_text = ScrolledText(self.gemini_frame, height=10, wrap=tk.WORD)
        self.gemini_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Differences tab
        self.differences_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.differences_frame, text="Differences")

        # Differences content
        self.create_differences_tab()

        # Final Output tab
        self.final_frame = ttk.Frame(self.results_notebook)
        self.results_notebook.add(self.final_frame, text="Final Output")

        self.final_text = ScrolledText(self.final_frame, height=10, wrap=tk.WORD)
        self.final_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.confidence_label = ttk.Label(self.final_frame, text="")
        self.confidence_label.pack(anchor=tk.E, padx=5, pady=(0, 6))

    def create_differences_tab(self):
        """Create the differences tab content."""
        # Differences list
        self.diff_tree = ttk.Treeview(self.differences_frame, columns=("Description",), show="tree headings")
        self.diff_tree.heading("#0", text="#")
        self.diff_tree.heading("Description", text="Description")
        self.diff_tree.column("#0", width=80)
        self.diff_tree.column("Description", width=200)

        diff_scrollbar = ttk.Scrollbar(self.differences_frame, orient="vertical", command=self.diff_tree.yview)
        self.diff_tree.configure(yscrollcommand=diff_scrollbar.set)

        self.diff_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        diff_scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)

        # Bind double-click event
        self.diff_tree.bind("<Double-1>", self.edit_difference)

    def load_data(self):
        """Load data from CSV file."""
        try:
            if self.csv_file.exists():
                self.load_csv_data()
                self.populate_image_list()
                self.load_existing_results()
                self.progress_label.config(text=f"Loaded {len(self.csv_data)} images")
            else:
                messagebox.showwarning("File Not Found",
                                     f"CSV file not found: {self.csv_file}")
        except Exception as e:
            messagebox.showerror("Error", f"Error loading data: {str(e)}")

    def load_csv_data(self):
        """Load CSV data into memory."""
        try:
            # Try UTF-8 with BOM first
            with open(self.csv_file, 'r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                self.csv_data = list(reader)
        except UnicodeDecodeError:
            # Fallback to regular UTF-8
            with open(self.csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                self.csv_data = list(reader)

        # Debug: Print column names to check for issues
        if self.csv_data:
            print("CSV columns found:", list(self.csv_data[0].keys()))
        else:
            print("No data found in CSV file")

    def load_csv_file(self):
        """Load a different CSV file."""
        file_path = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV files", "*.csv")]
        )
        if file_path:
            self.csv_file = Path(file_path)
            self.load_data()

    def populate_image_list(self):
        """Populate the image list treeview."""
        # Clear existing items
        for item in self.image_tree.get_children():
            self.image_tree.delete(item)

        # Add images
        for i, row in enumerate(self.csv_data):
            try:
                image_name = row.get('image', f'row_{i}')  # Fallback if 'image' column doesn't exist
                status = "Reviewed" if image_name in self.comparison_results else "Pending"
                self.image_tree.insert("", "end", iid=i, text=image_name, values=(status,))
            except Exception as e:
                print(f"Error processing row {i}: {e}")
                print(f"Row keys: {list(row.keys()) if row else 'No data'}")
                # Insert error row
                self.image_tree.insert("", "end", iid=i, text=f"ERROR_row_{i}", values=("Error",))

    def load_existing_results(self):
        """Load existing comparison results if available."""
        if self.results_file.exists():
            try:
                with open(self.results_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for item in data:
                        result = ComparisonResult.from_dict(item)
                        self.comparison_results[result.image_name] = result
            except Exception as e:
                print(f"Error loading existing results: {e}")

    def on_image_select(self, event):
        """Handle image selection from the tree."""
        selection = self.image_tree.selection()
        if selection:
            index = int(selection[0])
            self.current_index = index
            self.display_current_image()

    def display_current_image(self):
        """Display the current image and its OCR results."""
        if not self.csv_data or self.current_index >= len(self.csv_data):
            return

        current_row = self.csv_data[self.current_index]
        image_name = current_row.get('image', f'row_{self.current_index}')

        # Display image
        self.load_and_display_image(image_name)

        # Display OCR results
        self.openai_text.delete(1.0, tk.END)
        self.openai_text.insert(tk.END, current_row.get('openai_result', ''))

        self.gemini_text.delete(1.0, tk.END)
        self.gemini_text.insert(tk.END, current_row.get('gemini_result', ''))

        # Display differences if available
        self.display_differences(image_name)

        # Update image info
        tokens_info = f"Tokens: {current_row.get('openai_input_tokens', 'N/A')} input, {current_row.get('openai_output_tokens', 'N/A')} output"
        self.image_info_label.config(text=f"{image_name} | {tokens_info}")

    def load_and_display_image(self, image_name):
        """Load and display an image."""
        try:
            if image_name in self.image_cache:
                photo = self.image_cache[image_name]
            else:
                image_path = self.images_dir / image_name
                if image_path.exists():
                    # Load and resize image
                    pil_image = Image.open(image_path)
                    # Resize to fit display (max 400x400)
                    pil_image.thumbnail((400, 400), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(pil_image)
                    self.image_cache[image_name] = photo
                else:
                    photo = None

            if photo:
                self.image_label.config(image=photo, text="")
            else:
                self.image_label.config(image="", text=f"Image not found: {image_name}")

        except Exception as e:
            self.image_label.config(image="", text=f"Error loading image: {e}")

    def display_differences(self, image_name):
        """Display differences for the current image."""
        # Clear differences tree
        for item in self.diff_tree.get_children():
            self.diff_tree.delete(item)

        if image_name in self.comparison_results:
            result = self.comparison_results[image_name]
            differences = result.edited_differences

            for idx, diff_data in enumerate(differences):
                if isinstance(diff_data, dict) and 'description' in diff_data:
                    # iid as index to make editing easy
                    self.diff_tree.insert("", "end", iid=str(idx), text=f"{idx+1}",
                                          values=(diff_data.get('description', 'No description'),))

    def compare_current(self):
        """Compare current image's OCR results using LLM."""
        if not self.csv_data or self.current_index >= len(self.csv_data):
            messagebox.showwarning("Warning", "No image selected")
            return

        current_row = self.csv_data[self.current_index]
        image_name = current_row.get('image', f'row_{self.current_index}')
        openai_result = current_row.get('openai_result', '')
        gemini_result = current_row.get('gemini_result', '')

        if not openai_result or not gemini_result:
            messagebox.showwarning("Warning", "Missing OCR results for comparison")
            return

        # Start comparison in a separate thread
        self.compare_status.config(text="Comparing...")
        self.root.update()

        thread = threading.Thread(target=self._compare_async,
                                args=(image_name, openai_result, gemini_result))
        thread.daemon = True
        thread.start()

    def _compare_async(self, image_name, openai_result, gemini_result):
        """Perform comparison in a separate thread."""
        try:
            # Run comparison
            differences = self.comparator.compare_ocr_results_sync(openai_result, gemini_result)

            # Create or update comparison result
            if image_name in self.comparison_results:
                result = self.comparison_results[image_name]
                # Update source texts in case they changed in CSV reload
                result.openai_result = openai_result
                result.gemini_result = gemini_result
            else:
                result = ComparisonResult(image_name, openai_result, gemini_result)

            result.set_differences(differences)
            self.comparison_results[image_name] = result

            # Update UI in main thread
            self.root.after(0, self._comparison_complete, image_name)

        except Exception as e:
            self.root.after(0, self._comparison_error, str(e))

    def _comparison_complete(self, image_name):
        """Handle completion of comparison."""
        self.compare_status.config(text="Complete")
        self.display_differences(image_name)
        self.update_image_status(image_name, "Compared")

    def _comparison_error(self, error_msg):
        """Handle comparison error."""
        self.compare_status.config(text="Error")
        messagebox.showerror("Comparison Error", f"Error during comparison: {error_msg}")

    def update_image_status(self, image_name, status):
        """Update the status of an image in the tree."""
        for item_id in self.image_tree.get_children():
            item_text = self.image_tree.item(item_id)["text"]
            if item_text == image_name:
                self.image_tree.set(item_id, "Status", status)
                break

    def edit_difference(self, event):
        """Open edit dialog for a difference."""
        selection = self.diff_tree.selection()
        if not selection:
            return

        item_id = selection[0]
        try:
            index = int(item_id)
        except ValueError:
            return

        current_row = self.csv_data[self.current_index]
        image_name = current_row.get('image', f'row_{self.current_index}')

        if image_name in self.comparison_results:
            result = self.comparison_results[image_name]
            if 0 <= index < len(result.edited_differences):
                self._open_edit_dialog(image_name, index, result.edited_differences[index])

    def _open_edit_dialog(self, image_name, index, diff_data):
        """Open edit dialog for a specific difference."""
        dialog = EditDifferenceDialog(self.root, index, diff_data)
        if dialog.result:
            # Update the difference
            diff_update = {k: v for k, v in dialog.result.items() if k in ("openai", "gemini", "description")}
            choice_sel = dialog.result.get("selection")
            custom_val = dialog.result.get("custom_value", "")
            self.comparison_results[image_name].update_difference(index, diff_update)
            if choice_sel:
                self.comparison_results[image_name].set_choice(index, choice_sel, custom_val)
            # Refresh display
            self.display_differences(image_name)

    def build_final_output(self):
        """Build final output from teacher choices, using Gemini as base.

        - If both inputs are empty/non-math, final output becomes null (cleared view).
        - Shows low-confidence marker if applicable.
        """
        if not self.csv_data or self.current_index >= len(self.csv_data):
            messagebox.showwarning("Warning", "No image selected")
            return

        current_row = self.csv_data[self.current_index]
        image_name = current_row.get('image', f'row_{self.current_index}')
        if image_name not in self.comparison_results:
            messagebox.showwarning("Warning", "Please run comparison first")
            return

        result = self.comparison_results[image_name]
        merged = result.apply_choices(base='gemini')

        self.final_text.delete(1.0, tk.END)
        if merged is None:
            self.final_text.insert(tk.END, "")
        else:
            self.final_text.insert(tk.END, merged)

        # Confidence label and status
        if result.low_confidence:
            self.confidence_label.config(text=f"Low confidence: {result.confidence_reason}")
            self.update_image_status(image_name, "LowConf")
        else:
            self.confidence_label.config(text="")
            self.update_image_status(image_name, "Reviewed")
            result.mark_as_reviewed()

    def previous_image(self):
        """Go to previous image."""
        if self.current_index > 0:
            self.current_index -= 1
            self.image_tree.selection_set(str(self.current_index))
            self.display_current_image()

    def next_image(self):
        """Go to next image."""
        if self.current_index < len(self.csv_data) - 1:
            self.current_index += 1
            self.image_tree.selection_set(str(self.current_index))
            self.display_current_image()

    def save_results(self):
        """Save comparison results to file."""
        try:
            results_data = [result.to_dict() for result in self.comparison_results.values()]
            with open(self.results_file, 'w', encoding='utf-8') as f:
                json.dump(results_data, f, indent=2, ensure_ascii=False)

            messagebox.showinfo("Success", f"Results saved to {self.results_file}")

        except Exception as e:
            messagebox.showerror("Error", f"Error saving results: {str(e)}")

    def export_report(self):
        """Export comparison report."""
        try:
            export_path = filedialog.asksaveasfilename(
                title="Export Report",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json")]
            )

            if export_path:
                if export_path.endswith('.json'):
                    self._export_json_report(export_path)
                else:
                    self._export_csv_report(export_path)

                messagebox.showinfo("Success", f"Report exported to {export_path}")

        except Exception as e:
            messagebox.showerror("Error", f"Error exporting report: {str(e)}")

    def _export_csv_report(self, file_path):
        """Export CSV report."""
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Image', 'Differences Found', 'Reviewed', 'LowConfidence', 'Reason', 'FinalResult'])

            for result in self.comparison_results.values():
                diff_count = len(result.differences) if isinstance(result.differences, list) else len(result.differences or {})
                final_text = result.final_result if result.final_result is not None else ""
                writer.writerow([
                    result.image_name,
                    diff_count,
                    result.is_reviewed,
                    getattr(result, 'low_confidence', False),
                    getattr(result, 'confidence_reason', ''),
                    final_text
                ])

    def _export_json_report(self, file_path):
        """Export JSON report."""
        results_data = [result.to_dict() for result in self.comparison_results.values()]
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)

class EditDifferenceDialog:
    """Dialog for editing a difference and selecting the teacher's choice."""

    def __init__(self, parent, index: int, diff_data: Dict[str, Any]):
        self.result: Optional[Dict[str, Any]] = None

        # Create dialog window
        self.dialog = tk.Toplevel(parent)
        self.dialog.title(f"Edit difference #{index+1}")
        self.dialog.geometry("700x520")
        self.dialog.transient(parent)
        self.dialog.grab_set()

        # Center the dialog
        self.dialog.geometry("+%d+%d" % (parent.winfo_rootx() + 50, parent.winfo_rooty() + 50))

        self.create_widgets(diff_data)

        # Wait for dialog to close
        self.dialog.wait_window()

    def create_widgets(self, diff_data: Dict[str, Any]):
        """Create dialog widgets."""
        main_frame = ttk.Frame(self.dialog, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # OpenAI section
        ttk.Label(main_frame, text="OpenAI Result:").pack(anchor=tk.W)
        self.openai_text = ScrolledText(main_frame, height=6, wrap=tk.WORD)
        self.openai_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.openai_text.insert(tk.END, diff_data.get('openai', ''))

        # Gemini section
        ttk.Label(main_frame, text="Gemini Result:").pack(anchor=tk.W)
        self.gemini_text = ScrolledText(main_frame, height=6, wrap=tk.WORD)
        self.gemini_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.gemini_text.insert(tk.END, diff_data.get('gemini', ''))

        # Description section
        ttk.Label(main_frame, text="Description:").pack(anchor=tk.W)
        self.desc_text = ScrolledText(main_frame, height=3, wrap=tk.WORD)
        self.desc_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        self.desc_text.insert(tk.END, diff_data.get('description', ''))

        # Choice section
        choice_frame = ttk.LabelFrame(main_frame, text="Teacher Choice", padding="8")
        choice_frame.pack(fill=tk.X, pady=(0, 10))

        self.choice_var = tk.StringVar(value='gemini')
        ttk.Radiobutton(choice_frame, text="Dùng Gemini", value='gemini', variable=self.choice_var).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(choice_frame, text="Dùng OpenAI", value='openai', variable=self.choice_var).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(choice_frame, text="Tùy chỉnh", value='custom', variable=self.choice_var).pack(side=tk.LEFT)

        ttk.Label(choice_frame, text="Custom:").pack(side=tk.LEFT, padx=(12, 4))
        self.custom_entry = ttk.Entry(choice_frame, width=40)
        self.custom_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(button_frame, text="Cancel", command=self.cancel).pack(side=tk.RIGHT, padx=(5, 0))
        ttk.Button(button_frame, text="Save", command=self.save).pack(side=tk.RIGHT)

    def save(self):
        """Save the changes."""
        self.result = {
            'openai': self.openai_text.get(1.0, tk.END).strip(),
            'gemini': self.gemini_text.get(1.0, tk.END).strip(),
            'description': self.desc_text.get(1.0, tk.END).strip(),
            'selection': self.choice_var.get(),
            'custom_value': self.custom_entry.get().strip(),
        }
        self.dialog.destroy()

    def cancel(self):
        """Cancel the dialog."""
        self.result = None
        self.dialog.destroy()

def main():
    """Main function to run the application."""
    root = tk.Tk()
    app = OCRComparisonApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
